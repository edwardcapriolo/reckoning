#include "../../main/c/gpu/vector_gpu.h"

#include <stdint.h>

typedef void (*gpu_gemm_signature)(
    int64_t scratch_id,
    int64_t shader,
    const void *a,
    const void *a2,
    int aoffset,
    int alimit,
    int64_t bid,
    int64_t bid2,
    int boffset,
    int blimit,
    float *r,
    int roffset,
    int rlimit,
    int m,
    int n0,
    int n,
    int k,
    int lda,
    int ldb,
    int ldc,
    int m1_optimized
);

typedef void (*gpu_gemm_batch_signature)(
    int64_t scratch_id,
    int64_t shader,
    int batch_num,
    const void *a,
    const void *a2,
    int aoffset,
    int alimit,
    const int64_t *bid,
    const int64_t *bid2,
    int boffset,
    int blimit,
    float **r,
    int roffset,
    int rlimit,
    int m,
    int n0,
    int n,
    int k,
    int lda,
    int ldb,
    int ldc,
    int m1_optimized
);

typedef void (*tensor2_gpu_q4_device_signature)(
    int64_t scratch_id,
    int64_t shader,
    int64_t a,
    int64_t a2,
    int aoffset,
    int alimit,
    int a2offset,
    int a2limit,
    int64_t bid,
    int64_t bid2,
    int boffset,
    int blimit,
    int b2offset,
    int b2limit,
    int64_t r,
    int roffset,
    int rlimit,
    int m,
    int n0,
    int n,
    int k,
    int lda,
    int ldb,
    int ldc
);

int main(void) {
    gpu_gemm_signature single = gpu_gemm;
    gpu_gemm_batch_signature batch = gpu_gemm_batch;
    tensor2_gpu_q4_device_signature f32_device = tensor2_gpu_batch_dot_f32_q4_device;
    tensor2_gpu_q4_device_signature i8_device = tensor2_gpu_batch_dot_i8_q4_device;
    return single == 0 || batch == 0 || f32_device == 0 || i8_device == 0;
}
