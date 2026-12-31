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

static inline V exponential4(V x) {
    V lo = wasm_f32x4_splat(-88.f), hi = wasm_f32x4_splat(88.f);
    V mask = wasm_f32x4_gt(x, lo);
    x = wasm_f32x4_min(wasm_f32x4_max(x, lo), hi);
    V bias = wasm_v128_bitselect(wasm_f32x4_splat(0.5f), wasm_f32x4_splat(-0.5f), wasm_f32x4_ge(x, wasm_f32x4_splat(0.f)));
    V ki = wasm_i32x4_trunc_sat_f32x4(wasm_f32x4_add(wasm_f32x4_mul(x, wasm_f32x4_splat(1.4426950408889634f)), bias));
    V fk = wasm_f32x4_convert_i32x4(ki);
    V r = wasm_f32x4_sub(wasm_f32x4_sub(x, wasm_f32x4_mul(fk, wasm_f32x4_splat(0.693145751953125f))),
                         wasm_f32x4_mul(fk, wasm_f32x4_splat(1.428606765330187e-6f)));
    V p = wasm_f32x4_splat(0.0013888889f);
    p = wasm_f32x4_add(wasm_f32x4_splat(0.0083333338f), wasm_f32x4_mul(r, p));
    p = wasm_f32x4_add(wasm_f32x4_splat(0.0416666679f), wasm_f32x4_mul(r, p));
    p = wasm_f32x4_add(wasm_f32x4_splat(0.1666666716f), wasm_f32x4_mul(r, p));
    p = wasm_f32x4_add(wasm_f32x4_splat(0.5f), wasm_f32x4_mul(r, p));
    p = wasm_f32x4_add(wasm_f32x4_splat(1.f), wasm_f32x4_mul(r, p));
    p = wasm_f32x4_add(wasm_f32x4_splat(1.f), wasm_f32x4_mul(r, p));
    V scale = wasm_i32x4_shl(wasm_i32x4_add(ki, wasm_i32x4_splat(127)), 23);
    return wasm_v128_and(wasm_f32x4_mul(p, scale), mask);
}

static F gelu(F x) {
    F z = __builtin_fabsf(x) * 0.7071067811865475f, t = 1.f/(1.f+0.3275911f*z);
    F poly = ((((1.061405429f*t - 1.453152027f)*t + 1.421413741f)*t - 0.284496736f)*t + 0.254829592f)*t;
    return 0.5f*x*(1.f + __builtin_copysignf(1.f-poly*exponential(-z*z),x));
}

static inline V gelu4(V x) {
    V z = wasm_f32x4_mul(wasm_f32x4_abs(x), wasm_f32x4_splat(0.7071067811865475f));
    V t = wasm_f32x4_div(wasm_f32x4_splat(1.f), wasm_f32x4_add(wasm_f32x4_splat(1.f), wasm_f32x4_mul(wasm_f32x4_splat(0.3275911f), z)));
    V poly = wasm_f32x4_splat(1.061405429f);
    poly = wasm_f32x4_add(wasm_f32x4_splat(-1.453152027f), wasm_f32x4_mul(t, poly));
    poly = wasm_f32x4_add(wasm_f32x4_splat(1.421413741f), wasm_f32x4_mul(t, poly));
    poly = wasm_f32x4_add(wasm_f32x4_splat(-0.284496736f), wasm_f32x4_mul(t, poly));
    poly = wasm_f32x4_add(wasm_f32x4_splat(0.254829592f), wasm_f32x4_mul(t, poly));
    poly = wasm_f32x4_mul(t, poly);
    V erf_abs = wasm_f32x4_sub(wasm_f32x4_splat(1.f), wasm_f32x4_mul(poly, exponential4(wasm_f32x4_neg(wasm_f32x4_mul(z, z)))));
    V sign_bit = wasm_v128_and(x, wasm_i32x4_splat((int)0x80000000u));
    return wasm_f32x4_mul(wasm_f32x4_mul(wasm_f32x4_splat(0.5f), x), wasm_f32x4_add(wasm_f32x4_splat(1.f), wasm_v128_or(erf_abs, sign_bit)));
}

static inline F hsum4(V v) {
    V s = wasm_f32x4_add(v, wasm_i32x4_shuffle(v, v, 2, 3, 0, 1));
    s = wasm_f32x4_add(s, wasm_i32x4_shuffle(s, s, 1, 0, 3, 2));
    return wasm_f32x4_extract_lane(s, 0);
}

static inline V hsum4x4(V d0, V d1, V d2, V d3) {
    V t0 = wasm_f32x4_add(wasm_i32x4_shuffle(d0, d1, 0, 1, 4, 5), wasm_i32x4_shuffle(d0, d1, 2, 3, 6, 7));
    V t1 = wasm_f32x4_add(wasm_i32x4_shuffle(d2, d3, 0, 1, 4, 5), wasm_i32x4_shuffle(d2, d3, 2, 3, 6, 7));
    return wasm_f32x4_add(wasm_i32x4_shuffle(t0, t1, 0, 2, 4, 6), wasm_i32x4_shuffle(t0, t1, 1, 3, 5, 7));
}

static void norm(const F *x, F *y, const F *params, U d) {
    V vsum=wasm_f32x4_splat(0.f);
    U j=0;
    for (; j+4<=d; j+=4) vsum=wasm_f32x4_add(vsum,wasm_v128_load(x+j));
    F mean=hsum4(vsum);
    for (; j<d; j++) mean+=x[j];
    mean/=d;
    V vmean=wasm_f32x4_splat(mean), vvar=wasm_f32x4_splat(0.f);
    for (j=0; j+4<=d; j+=4) {
        V r=wasm_f32x4_sub(wasm_v128_load(x+j),vmean);
        vvar=wasm_f32x4_add(vvar,wasm_f32x4_mul(r,r));
    }
    F var=hsum4(vvar);
    for (; j<d; j++) { F r=x[j]-mean; var+=r*r; }
    F inv=1.f/__builtin_sqrtf(var/d + 1e-5f);
    V vinv=wasm_f32x4_splat(inv);
    for (j=0; j+4<=d; j+=4) {
        V centered=wasm_f32x4_mul(wasm_f32x4_sub(wasm_v128_load(x+j),vmean),vinv);
        wasm_v128_store(y+j,wasm_f32x4_add(wasm_f32x4_mul(centered,wasm_v128_load(params+j)),wasm_v128_load(params+d+j)));
    }
    for (; j<d; j++) y[j]=(x[j]-mean)*inv*params[j]+params[d+j];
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
    if (span == 16) {
        for (U h=0; h<d; h+=16) {
            V q0=wasm_v128_load(q+h), q1=wasm_v128_load(q+h+4);
            V q2=wasm_v128_load(q+h+8), q3=wasm_v128_load(q+h+12);
            F max=-__builtin_inff(), sum=0.f;
            for (U r=0; r<n; r++) {
                const F *key=kv+2*r*d+h;
                V dot=wasm_f32x4_add(wasm_f32x4_mul(q0,wasm_v128_load(key)),
                                     wasm_f32x4_mul(q1,wasm_v128_load(key+4)));
                dot=wasm_f32x4_add(dot,wasm_f32x4_add(wasm_f32x4_mul(q2,wasm_v128_load(key+8)),
                                                      wasm_f32x4_mul(q3,wasm_v128_load(key+12))));
                F sc=hsum4(dot)*scale;
                scores[r]=sc;
                if (sc>max) max=sc;
            }
            V o0=wasm_f32x4_splat(0.f), o1=o0, o2=o0, o3=o0;
            V vmax=wasm_f32x4_splat(max);
            U r=0;
            for (; r+4<=n; r+=4) {
                V w4=exponential4(wasm_f32x4_sub(wasm_v128_load(scores+r),vmax));
                sum+=hsum4(w4);
                V w0=wasm_i32x4_shuffle(w4,w4,0,0,0,0), w1=wasm_i32x4_shuffle(w4,w4,1,1,1,1);
                V w2=wasm_i32x4_shuffle(w4,w4,2,2,2,2), w3=wasm_i32x4_shuffle(w4,w4,3,3,3,3);
                const F *v0=kv+(2*r+1)*d+h, *v1=v0+2*d, *v2=v1+2*d, *v3=v2+2*d;
                o0=wasm_f32x4_add(o0,wasm_f32x4_add(wasm_f32x4_mul(w0,wasm_v128_load(v0)),wasm_f32x4_mul(w1,wasm_v128_load(v1))));
                o0=wasm_f32x4_add(o0,wasm_f32x4_add(wasm_f32x4_mul(w2,wasm_v128_load(v2)),wasm_f32x4_mul(w3,wasm_v128_load(v3))));
                o1=wasm_f32x4_add(o1,wasm_f32x4_add(wasm_f32x4_mul(w0,wasm_v128_load(v0+4)),wasm_f32x4_mul(w1,wasm_v128_load(v1+4))));
                o1=wasm_f32x4_add(o1,wasm_f32x4_add(wasm_f32x4_mul(w2,wasm_v128_load(v2+4)),wasm_f32x4_mul(w3,wasm_v128_load(v3+4))));
                o2=wasm_f32x4_add(o2,wasm_f32x4_add(wasm_f32x4_mul(w0,wasm_v128_load(v0+8)),wasm_f32x4_mul(w1,wasm_v128_load(v1+8))));
                o2=wasm_f32x4_add(o2,wasm_f32x4_add(wasm_f32x4_mul(w2,wasm_v128_load(v2+8)),wasm_f32x4_mul(w3,wasm_v128_load(v3+8))));
                o3=wasm_f32x4_add(o3,wasm_f32x4_add(wasm_f32x4_mul(w0,wasm_v128_load(v0+12)),wasm_f32x4_mul(w1,wasm_v128_load(v1+12))));
                o3=wasm_f32x4_add(o3,wasm_f32x4_add(wasm_f32x4_mul(w2,wasm_v128_load(v2+12)),wasm_f32x4_mul(w3,wasm_v128_load(v3+12))));
            }
            for (; r<n; r++) {
                F w=exponential(scores[r]-max);
                sum+=w;
                const F *val=kv+(2*r+1)*d+h;
                V vw=wasm_f32x4_splat(w);
                o0=wasm_f32x4_add(o0,wasm_f32x4_mul(vw,wasm_v128_load(val)));
                o1=wasm_f32x4_add(o1,wasm_f32x4_mul(vw,wasm_v128_load(val+4)));
                o2=wasm_f32x4_add(o2,wasm_f32x4_mul(vw,wasm_v128_load(val+8)));
                o3=wasm_f32x4_add(o3,wasm_f32x4_mul(vw,wasm_v128_load(val+12)));
            }
            V inv=wasm_f32x4_splat(1.f/sum);
            wasm_v128_store(out+h,wasm_f32x4_mul(o0,inv));
            wasm_v128_store(out+h+4,wasm_f32x4_mul(o1,inv));
            wasm_v128_store(out+h+8,wasm_f32x4_mul(o2,inv));
            wasm_v128_store(out+h+12,wasm_f32x4_mul(o3,inv));
        }
        return;
    }
    for (U i=0; i<d; i++) out[i]=0.f;
    for (U h=0; h<d; h+=span) {
        F max=-__builtin_inff(), sum=0.f;
        for (U r=0; r<n; r++) {
            const F *key=kv+2*r*d;
            V dot=wasm_f32x4_splat(0.f);
            U j=h;
            for (; j+4<=h+span; j+=4)
                dot=wasm_f32x4_add(dot,wasm_f32x4_mul(wasm_v128_load(q+j),wasm_v128_load(key+j)));
            F score=hsum4(dot);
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

static void attend_cross4(const F *q, const F *kv, U n, U d, U span, U stride, F *scores, F *out) {
    if (span != 16) {
        for (U b=0; b<4; b++) attend(q+b*stride,kv,n,d,span,scores,out+b*stride);
        return;
    }
    V vscale=wasm_f32x4_splat(0.25f);
    const F *qa=q, *qb=q+stride, *qc=q+2*stride, *qd=q+3*stride;
    for (U h=0; h<d; h+=16) {
        V qa0=wasm_v128_load(qa+h), qa1=wasm_v128_load(qa+h+4), qa2=wasm_v128_load(qa+h+8), qa3=wasm_v128_load(qa+h+12);
        V qb0=wasm_v128_load(qb+h), qb1=wasm_v128_load(qb+h+4), qb2=wasm_v128_load(qb+h+8), qb3=wasm_v128_load(qb+h+12);
        V qc0=wasm_v128_load(qc+h), qc1=wasm_v128_load(qc+h+4), qc2=wasm_v128_load(qc+h+8), qc3=wasm_v128_load(qc+h+12);
        V qd0=wasm_v128_load(qd+h), qd1=wasm_v128_load(qd+h+4), qd2=wasm_v128_load(qd+h+8), qd3=wasm_v128_load(qd+h+12);
        V max4=wasm_f32x4_splat(-__builtin_inff()), sum4=wasm_f32x4_splat(0.f);
        for (U r=0; r<n; r++) {
            const F *key=kv+2*r*d+h;
            V k0=wasm_v128_load(key), k1=wasm_v128_load(key+4), k2=wasm_v128_load(key+8), k3=wasm_v128_load(key+12);
            V da=wasm_f32x4_add(wasm_f32x4_add(wasm_f32x4_mul(qa0,k0),wasm_f32x4_mul(qa1,k1)),
                                wasm_f32x4_add(wasm_f32x4_mul(qa2,k2),wasm_f32x4_mul(qa3,k3)));
            V db=wasm_f32x4_add(wasm_f32x4_add(wasm_f32x4_mul(qb0,k0),wasm_f32x4_mul(qb1,k1)),
                                wasm_f32x4_add(wasm_f32x4_mul(qb2,k2),wasm_f32x4_mul(qb3,k3)));
            V dc=wasm_f32x4_add(wasm_f32x4_add(wasm_f32x4_mul(qc0,k0),wasm_f32x4_mul(qc1,k1)),
                                wasm_f32x4_add(wasm_f32x4_mul(qc2,k2),wasm_f32x4_mul(qc3,k3)));
            V dd=wasm_f32x4_add(wasm_f32x4_add(wasm_f32x4_mul(qd0,k0),wasm_f32x4_mul(qd1,k1)),
                                wasm_f32x4_add(wasm_f32x4_mul(qd2,k2),wasm_f32x4_mul(qd3,k3)));
            V sc=wasm_f32x4_mul(hsum4x4(da,db,dc,dd),vscale);
            wasm_v128_store(scores+4*r,sc);
            max4=wasm_f32x4_max(max4,sc);
        }
        V oa0=wasm_f32x4_splat(0.f),oa1=oa0,oa2=oa0,oa3=oa0;
        V ob0=oa0,ob1=oa0,ob2=oa0,ob3=oa0;
        V oc0=oa0,oc1=oa0,oc2=oa0,oc3=oa0;
        V od0=oa0,od1=oa0,od2=oa0,od3=oa0;
        for (U r=0; r<n; r++) {
            V w4=exponential4(wasm_f32x4_sub(wasm_v128_load(scores+4*r),max4));
            sum4=wasm_f32x4_add(sum4,w4);
            V wa=wasm_i32x4_shuffle(w4,w4,0,0,0,0), wb=wasm_i32x4_shuffle(w4,w4,1,1,1,1);
            V wc=wasm_i32x4_shuffle(w4,w4,2,2,2,2), wd=wasm_i32x4_shuffle(w4,w4,3,3,3,3);
            const F *val=kv+(2*r+1)*d+h;
            V v0=wasm_v128_load(val), v1=wasm_v128_load(val+4), v2=wasm_v128_load(val+8), v3=wasm_v128_load(val+12);
            oa0=wasm_f32x4_add(oa0,wasm_f32x4_mul(wa,v0)); oa1=wasm_f32x4_add(oa1,wasm_f32x4_mul(wa,v1));
            oa2=wasm_f32x4_add(oa2,wasm_f32x4_mul(wa,v2)); oa3=wasm_f32x4_add(oa3,wasm_f32x4_mul(wa,v3));
            ob0=wasm_f32x4_add(ob0,wasm_f32x4_mul(wb,v0)); ob1=wasm_f32x4_add(ob1,wasm_f32x4_mul(wb,v1));
            ob2=wasm_f32x4_add(ob2,wasm_f32x4_mul(wb,v2)); ob3=wasm_f32x4_add(ob3,wasm_f32x4_mul(wb,v3));
            oc0=wasm_f32x4_add(oc0,wasm_f32x4_mul(wc,v0)); oc1=wasm_f32x4_add(oc1,wasm_f32x4_mul(wc,v1));
            oc2=wasm_f32x4_add(oc2,wasm_f32x4_mul(wc,v2)); oc3=wasm_f32x4_add(oc3,wasm_f32x4_mul(wc,v3));
            od0=wasm_f32x4_add(od0,wasm_f32x4_mul(wd,v0)); od1=wasm_f32x4_add(od1,wasm_f32x4_mul(wd,v1));
            od2=wasm_f32x4_add(od2,wasm_f32x4_mul(wd,v2)); od3=wasm_f32x4_add(od3,wasm_f32x4_mul(wd,v3));
        }
        V inv4=wasm_f32x4_div(wasm_f32x4_splat(1.f),sum4);
        V ia=wasm_i32x4_shuffle(inv4,inv4,0,0,0,0), ib=wasm_i32x4_shuffle(inv4,inv4,1,1,1,1);
        V ic=wasm_i32x4_shuffle(inv4,inv4,2,2,2,2), id=wasm_i32x4_shuffle(inv4,inv4,3,3,3,3);
        F *fa=out+h, *fb=out+stride+h, *fc=out+2*stride+h, *fd=out+3*stride+h;
        wasm_v128_store(fa,wasm_f32x4_mul(oa0,ia)); wasm_v128_store(fa+4,wasm_f32x4_mul(oa1,ia));
        wasm_v128_store(fa+8,wasm_f32x4_mul(oa2,ia)); wasm_v128_store(fa+12,wasm_f32x4_mul(oa3,ia));
        wasm_v128_store(fb,wasm_f32x4_mul(ob0,ib)); wasm_v128_store(fb+4,wasm_f32x4_mul(ob1,ib));
        wasm_v128_store(fb+8,wasm_f32x4_mul(ob2,ib)); wasm_v128_store(fb+12,wasm_f32x4_mul(ob3,ib));
        wasm_v128_store(fc,wasm_f32x4_mul(oc0,ic)); wasm_v128_store(fc+4,wasm_f32x4_mul(oc1,ic));
        wasm_v128_store(fc+8,wasm_f32x4_mul(oc2,ic)); wasm_v128_store(fc+12,wasm_f32x4_mul(oc3,ic));
        wasm_v128_store(fd,wasm_f32x4_mul(od0,id)); wasm_v128_store(fd+4,wasm_f32x4_mul(od1,id));
        wasm_v128_store(fd+8,wasm_f32x4_mul(od2,id)); wasm_v128_store(fd+12,wasm_f32x4_mul(od3,id));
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
        if (count == 4) attend_cross4(qkv,block->cross,m->n,d,span,stride,scores,mixed);
        else for (U b=0; b<count; b++)
            attend(qkv+b*stride,block->cross,m->n,d,span,scores,mixed+b*stride);
        dense_batch(mixed,x,block->cproj,d,d,1,stride,count);
        for (U b=0; b<count; b++) norm(x+b*stride,normalized+b*stride,block->ln2,d);
        dense_batch(normalized,hidden,block->fc1,d,m->width,0,stride,count);
        for (U b=0; b<count; b++) {
            F *row=hidden+b*stride;
            U j=0;
            for (; j+4<=m->width; j+=4) wasm_v128_store(row+j,gelu4(wasm_v128_load(row+j)));
            for (; j<m->width; j++) row[j]=gelu(row[j]);
        }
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
