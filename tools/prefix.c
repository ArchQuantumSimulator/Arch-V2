// Build with python tools/build_prefix.py. The browser supplies only math.exp.
// Each model has a shared cross-attention cache plus self-attention K,V rows
// for the current prefix. A depth-first traversal can reuse sibling storage.
#include <wasm_simd128.h>
typedef unsigned int U;
typedef float F;
typedef v128_t V;

__attribute__((import_module("math"), import_name("exp"))) extern F exponential(F x);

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

__attribute__((export_name("step")))
F step(Model *m, U i, U prev, F left, F right) {
    U d=m->d, span=d/m->heads;
    F *x=m->scratch, *normalized=x+d, *qkv=normalized+d, *mixed=qkv+3*d;
    F *hidden=mixed+d, *scores=hidden+m->width;
    const F *token=i ? m->bits+prev*d : m->bos;
    for (U j=0; j<d; j++)
        x[j]=m->base[i*d+j]+token[j]+m->input[j]+m->input[d+2*j]*left+m->input[d+2*j+1]*right;
    for (U k=0; k<m->count; k++) {
        Block *b=&m->blocks[k];
        norm(x,normalized,b->ln1,d);
        linear(normalized,qkv,b->qkv,d,3*d,0);
        for (U j=0; j<2*d; j++) b->cache[2*i*d+j]=qkv[d+j];
        attend(qkv,b->cache,i+1,d,span,scores,mixed);
        linear(mixed,x,b->proj,d,d,1);
        norm(x,normalized,b->ln_cross,d);
        linear(normalized,qkv,b->cq,d,d,0);
        attend(qkv,b->cross,m->n,d,span,scores,mixed);
        linear(mixed,x,b->cproj,d,d,1);
        norm(x,normalized,b->ln2,d);
        linear(normalized,hidden,b->fc1,d,m->width,0);
        for (U j=0; j<m->width; j++) hidden[j]=gelu(hidden[j]);
        linear(hidden,x,b->fc2,m->width,d,1);
    }
    norm(x,normalized,m->last,d);
    linear(normalized,qkv,m->head,d,2,0);
    return qkv[0]-qkv[1];
}
