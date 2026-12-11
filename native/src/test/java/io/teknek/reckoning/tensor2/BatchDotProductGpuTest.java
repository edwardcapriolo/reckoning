package io.teknek.reckoning.tensor2;

import org.junit.jupiter.api.Test;
import org.junit.jupiter.params.ParameterizedTest;
import org.junit.jupiter.params.provider.MethodSource;

class BatchDotProductGpuTest {
    @ParameterizedTest(name = "gpu {0} {1}")
    @MethodSource("io.teknek.reckoning.tensor2.BatchDotProductTestSupport#gpuSharedI8Q4Cases")
    void gpuSharedI8Q4CasesMatchCpuOracle(BatchDotProductFuzzCases.Case c, GemmKernel kernel) {
        BatchDotProductTestSupport.gpuSharedI8Q4CasesMatchCpuOracle(c, kernel);
    }

    @Test
    void gpuSingleSharedI8Q4CaseMatchesCpuOracle() {
        BatchDotProductTestSupport.gpuSingleSharedI8Q4CaseMatchesCpuOracle();
    }

    @Test
    void gpuQ4LeadingTransposeViewMatchesCpuOracle() {
        BatchDotProductTestSupport.gpuQ4LeadingTransposeViewMatchesCpuOracle();
    }
}
