/* CPU comparison probe: FP16 operands, NEON FP32 accumulation, M=1 only.
 * No model runtime, no NPU. Avoids keeping a separate FP32 copy of the weights.
 */
#include <arm_neon.h>
#include <stdint.h>
#include <omp.h>
int probe_cpu_fp16_gemv(const uint16_t *a,const uint16_t *w,float *out,int K,int N,int threads) {
    if(!a||!w||!out||K<=0||N<=0||K%16||threads<1)return -1;
    #pragma omp parallel for num_threads(threads) schedule(static)
    for(int n=0;n<N;++n) {
        float32x4_t s0=vdupq_n_f32(0),s1=s0,s2=s0,s3=s0;
        const float16_t *row=(const float16_t *)(w+(int64_t)n*K);
        const float16_t *act=(const float16_t *)a;
        for(int k=0;k<K;k+=16) {
            float16x8_t a0=vld1q_f16(act+k),a1=vld1q_f16(act+k+8);
            float16x8_t b0=vld1q_f16(row+k),b1=vld1q_f16(row+k+8);
            s0=vfmaq_f32(s0,vcvt_f32_f16(vget_low_f16(a0)),vcvt_f32_f16(vget_low_f16(b0)));
            s1=vfmaq_f32(s1,vcvt_f32_f16(vget_high_f16(a0)),vcvt_f32_f16(vget_high_f16(b0)));
            s2=vfmaq_f32(s2,vcvt_f32_f16(vget_low_f16(a1)),vcvt_f32_f16(vget_low_f16(b1)));
            s3=vfmaq_f32(s3,vcvt_f32_f16(vget_high_f16(a1)),vcvt_f32_f16(vget_high_f16(b1)));
        }
        out[n]=vaddvq_f32(vaddq_f32(vaddq_f32(s0,s1),vaddq_f32(s2,s3)));
    }
    return 0;
}
