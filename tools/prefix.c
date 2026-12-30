// Build with python tools/build_prefix.py. The browser supplies only math.exp.
// Each model has a shared cross-attention cache plus self-attention K,V rows
// for the current prefix. A depth-first traversal can reuse sibling storage.
#include <wasm_simd128.h>
typedef unsigned int U;
typedef float F;
typedef v128_t V;

static inline F exponential(F x) {
    if (x <= -88.f) return 0.f;
    if (x >= 88.f) x = 88.f;
    int k = (int)(x * 1.4426950408889634f + (x >= 0.f ? 0.5f : -0.5f));
    F fk = (F)k;
    F r = (x - fk * 0.693145751953125f) - fk * 1.428606765330187e-6f;
    F p = 1.f + r * (1.f + r * (0.5f + r * (0.1666666716f + r * (0.0416666679f + r * (0.0083333338f + r * 0.0013888889f)))));
    union { int i; F f; } scale = { (k + 127) << 23 };
    return p * scale.f;
}

static F gelu(F x) {
    F z = __builtin_fabsf(x) * 0.7071067811865475f, t = 1.f/(1.f+0.3275911f*z);
    F poly = ((((1.061405429f*t - 1.453152027f)*t + 1.421413741f)*t - 0.284496736f)*t + 0.254829592f)*t;
    return 0.5f*x*(1.f + __builtin_copysignf(1.f-poly*exponential(-z*z),x));
}

static void norm(const F *x, F *y, const F *params, U d) {
    F mean = 0.f, var = 0.f;
    for (U j=0; j<d; j++) mean += x[j];
    mean /= d;
    for (U j=0; j<d; j++) { F r=x[j]-mean; var += r*r; }
    F inv=1.f/__builtin_sqrtf(var/d + 1e-5f);
    for (U j=0; j<d; j++) y[j]=(x[j]-mean)*inv*params[j]+params[d+j];
}

// Each 16-output tile stores consecutive weights for the same input.
// The scalar tail also handles arbitrary feed-forward widths.
static void linear(const F *x, F *y, const F *params, U cols, U rows, int residual) {
    const F *w=params+rows;
    U i=0;
    for (; i+16<=rows; i+=16) {
        V a=wasm_v128_load(params+i), b=wasm_v128_load(params+i+4);
        V c=wasm_v128_load(params+i+8), e=wasm_v128_load(params+i+12);
        for (U k=0; k<cols; k++,w+=16) {
            V u=wasm_f32x4_splat(x[k]);
            a=wasm_f32x4_add(a,wasm_f32x4_mul(u,wasm_v128_load(w)));
            b=wasm_f32x4_add(b,wasm_f32x4_mul(u,wasm_v128_load(w+4)));
            c=wasm_f32x4_add(c,wasm_f32x4_mul(u,wasm_v128_load(w+8)));
            e=wasm_f32x4_add(e,wasm_f32x4_mul(u,wasm_v128_load(w+12)));
        }
        if (residual) {
            a=wasm_f32x4_add(a,wasm_v128_load(y+i));
            b=wasm_f32x4_add(b,wasm_v128_load(y+i+4));
            c=wasm_f32x4_add(c,wasm_v128_load(y+i+8));
            e=wasm_f32x4_add(e,wasm_v128_load(y+i+12));
        }
        wasm_v128_store(y+i,a); wasm_v128_store(y+i+4,b);
        wasm_v128_store(y+i+8,c); wasm_v128_store(y+i+12,e);
    }
    for (; i<rows; i++) {
        F v=params[i];
        for (U k=0; k<cols; k++) v+=x[k]*(*w++);
        y[i]=residual ? y[i]+v : v;
    }
}

static void attend(const F *q, const F *kv, U n, U d, U span, F *scores, F *out) {
    F scale=1.f/__builtin_sqrtf(span);
    for (U i=0; i<d; i++) out[i]=0.f;
    for (U h=0; h<d; h+=span) {
        F max=-__builtin_inff(), sum=0.f;
        for (U r=0; r<n; r++) {
            const F *key=kv+2*r*d;
            V dot=wasm_f32x4_splat(0.f);
            U j=h;
            for (; j+4<=h+span; j+=4)
                dot=wasm_f32x4_add(dot,wasm_f32x4_mul(wasm_v128_load(q+j),wasm_v128_load(key+j)));
            F score=wasm_f32x4_extract_lane(dot,0)+wasm_f32x4_extract_lane(dot,1)
                   +wasm_f32x4_extract_lane(dot,2)+wasm_f32x4_extract_lane(dot,3);
            for (; j<h+span; j++) score+=q[j]*key[j];
            scores[r]=score*scale;
            if (scores[r]>max) max=scores[r];
        }
        for (U r=0; r<n; r++) {
            F weight=exponential(scores[r]-max);
            sum+=weight;
            const F *val=kv+(2*r+1)*d;
            V v=wasm_f32x4_splat(weight);
            U j=h;
            for (; j+4<=h+span; j+=4)
                wasm_v128_store(out+j,wasm_f32x4_add(wasm_v128_load(out+j),wasm_f32x4_mul(v,wasm_v128_load(val+j))));
            for (; j<h+span; j++) out[j]+=weight*val[j];
        }
        for (U j=h; j<h+span; j++) out[j]/=sum;
    }
}

// Pointers are supplied by the loader, independent of the weight file.
typedef struct {
    F *ln1,*qkv,*proj,*ln_cross,*cq,*cproj,*ln2,*fc1,*fc2,*cross,*cache;
} Block;
typedef struct {
    U n,d,width,heads,count;
    F *base,*bos,*bits,*input,*last,*head,*scratch;
    Block blocks[];
} Model;

// A batch of four shots shares every matrix load. Columns are accumulated
// in the same order as in linear(), preserving single-shot precision.
static void dense_batch(const F *x, F *y, const F *params, U cols, U rows,
                        int residual, U stride, U count) {
    if (count == 1 || rows%16) {
        for (U b=0; b<count; b++) linear(x+b*stride,y+b*stride,params,cols,rows,residual);
        return;
    }
    const F *w=params+rows;
    for (U i=0; i<rows; i+=16,w+=16*cols) {
        for (U h=0; h<16; h+=8) {
            V a0=wasm_v128_load(params+i+h), a1=wasm_v128_load(params+i+h+4);
            V b0=a0,b1=a1,c0=a0,c1=a1,e0=a0,e1=a1;
            for (U j=0; j<cols; j++) {
                V l=wasm_v128_load(w+16*j+h), r=wasm_v128_load(w+16*j+h+4);
                V a=wasm_v128_load32_splat(x+j), b=wasm_v128_load32_splat(x+j+stride);
                V c=wasm_v128_load32_splat(x+j+2*stride), e=wasm_v128_load32_splat(x+j+3*stride);
                a0=wasm_f32x4_add(a0,wasm_f32x4_mul(a,l));
                a1=wasm_f32x4_add(a1,wasm_f32x4_mul(a,r));
                b0=wasm_f32x4_add(b0,wasm_f32x4_mul(b,l));
                b1=wasm_f32x4_add(b1,wasm_f32x4_mul(b,r));
                c0=wasm_f32x4_add(c0,wasm_f32x4_mul(c,l));
                c1=wasm_f32x4_add(c1,wasm_f32x4_mul(c,r));
                e0=wasm_f32x4_add(e0,wasm_f32x4_mul(e,l));
                e1=wasm_f32x4_add(e1,wasm_f32x4_mul(e,r));
            }
            F *out=y+i+h;
            if (residual) {
                a0=wasm_f32x4_add(a0,wasm_v128_load(out));
                a1=wasm_f32x4_add(a1,wasm_v128_load(out+4));
                b0=wasm_f32x4_add(b0,wasm_v128_load(out+stride));
                b1=wasm_f32x4_add(b1,wasm_v128_load(out+stride+4));
                c0=wasm_f32x4_add(c0,wasm_v128_load(out+2*stride));
                c1=wasm_f32x4_add(c1,wasm_v128_load(out+2*stride+4));
                e0=wasm_f32x4_add(e0,wasm_v128_load(out+3*stride));
                e1=wasm_f32x4_add(e1,wasm_v128_load(out+3*stride+4));
            }
            wasm_v128_store(out,a0); wasm_v128_store(out+4,a1);
            wasm_v128_store(out+stride,b0); wasm_v128_store(out+stride+4,b1);
            wasm_v128_store(out+2*stride,c0); wasm_v128_store(out+2*stride+4,c1);
            wasm_v128_store(out+3*stride,e0); wasm_v128_store(out+3*stride+4,e1);
        }
    }
}

// Each shot gets its own previous bit, conditional inputs and K,V rows.
// Cross-attention keys and values come from the common circuit pass.
static F *decode(Model *m, U i, U previous, F *inputs, U count) {
    U d=m->d, span=d/m->heads, stride=6*d+m->width;
    F *x=m->scratch, *normalized=x+d, *qkv=normalized+d, *mixed=qkv+3*d;
    F *hidden=mixed+d, *scores=x+count*stride;
    for (U b=0; b<count; b++) {
        const F *token=i ? m->bits+((previous>>b)&1)*d : m->bos;
        F left=inputs[2*b], right=inputs[2*b+1];
        for (U j=0; j<d; j++)
            x[b*stride+j]=m->base[i*d+j]+token[j]+m->input[j]+m->input[d+2*j]*left+m->input[d+2*j+1]*right;
    }
    for (U k=0; k<m->count; k++) {
        Block *block=&m->blocks[k];
        for (U b=0; b<count; b++) norm(x+b*stride,normalized+b*stride,block->ln1,d);
        dense_batch(normalized,qkv,block->qkv,d,3*d,0,stride,count);
        for (U b=0; b<count; b++) {
            F *cache=block->cache+2*b*m->n*d;
            for (U j=0; j<2*d; j++) cache[2*i*d+j]=qkv[b*stride+d+j];
            attend(qkv+b*stride,cache,i+1,d,span,scores,mixed+b*stride);
        }
        dense_batch(mixed,x,block->proj,d,d,1,stride,count);
        for (U b=0; b<count; b++) norm(x+b*stride,normalized+b*stride,block->ln_cross,d);
        dense_batch(normalized,qkv,block->cq,d,d,0,stride,count);
        for (U b=0; b<count; b++)
            attend(qkv+b*stride,block->cross,m->n,d,span,scores,mixed+b*stride);
        dense_batch(mixed,x,block->cproj,d,d,1,stride,count);
        for (U b=0; b<count; b++) norm(x+b*stride,normalized+b*stride,block->ln2,d);
        dense_batch(normalized,hidden,block->fc1,d,m->width,0,stride,count);
        for (U b=0; b<count; b++) for (U j=0; j<m->width; j++)
            hidden[b*stride+j]=gelu(hidden[b*stride+j]);
        dense_batch(hidden,x,block->fc2,m->width,d,1,stride,count);
    }
    for (U b=0; b<count; b++) {
        norm(x+b*stride,normalized+b*stride,m->last,d);
        linear(normalized+b*stride,qkv+b*stride,m->head,d,2,0);
        scores[b]=qkv[b*stride]-qkv[b*stride+1];
    }
    return scores;
}

__attribute__((export_name("step")))
F step(Model *m, U i, U prev, F left, F right) {
    F inputs[]={left,right};
    return decode(m,i,prev,inputs,1)[0];
}

__attribute__((export_name("batch")))
F *batch(Model *m, U i, U prev, F a, F b, F c, F e, F f, F g, F h, F j) {
    F inputs[]={a,b,c,e,f,g,h,j};
    return decode(m,i,prev,inputs,4);
}

// The projected measurement needs two Hermitian quadratic forms over the
// same complex overlap matrix. One f64 lane accumulates each outcome.
__attribute__((export_name("masses")))
void masses(double *v, U length, const double *g) {
    V total=wasm_f64x2_splat(0.);
    for (U a=0; a<length; a+=4) {
        V v0=wasm_v128_load(v+a), v1=wasm_v128_load(v+a+2);
        V ar=wasm_i64x2_shuffle(v0,v1,0,2), ai=wasm_i64x2_shuffle(v0,v1,1,3);
        V diag=wasm_f64x2_add(wasm_f64x2_mul(ar,ar),wasm_f64x2_mul(ai,ai));
        total=wasm_f64x2_add(total,wasm_f64x2_mul(wasm_v128_load64_splat(g),diag));
        g+=2;
        V pair=wasm_f64x2_splat(0.);
        for (U b=a+4; b<length; b+=4,g+=2) {
            V z0=wasm_v128_load(v+b), z1=wasm_v128_load(v+b+2);
            V br=wasm_i64x2_shuffle(z0,z1,0,2), bi=wasm_i64x2_shuffle(z0,z1,1,3);
            V re=wasm_f64x2_add(wasm_f64x2_mul(ar,br),wasm_f64x2_mul(ai,bi));
            V im=wasm_f64x2_sub(wasm_f64x2_mul(ar,bi),wasm_f64x2_mul(ai,br));
            V real=wasm_f64x2_mul(wasm_v128_load64_splat(g),re);
            V imag=wasm_f64x2_mul(wasm_v128_load64_splat(g+1),im);
            pair=wasm_f64x2_add(pair,wasm_f64x2_sub(real,imag));
        }
        total=wasm_f64x2_add(total,wasm_f64x2_add(pair,pair));
    }
    wasm_v128_store(v,total);
}
