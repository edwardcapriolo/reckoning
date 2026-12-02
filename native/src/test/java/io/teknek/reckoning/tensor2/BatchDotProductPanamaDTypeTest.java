package io.teknek.reckoning.tensor2;

import org.junit.jupiter.params.ParameterizedTest;
import org.junit.jupiter.params.provider.MethodSource;

class BatchDotProductPanamaDTypeTest {
    @ParameterizedTest(name = "panama strict {0} {1}")
    @MethodSource("io.teknek.reckoning.tensor2.BatchDotProductTestSupport#panamaStrictDTypeCases")
    void panamaBatchDotProductSupportsProductionDTypesWithoutFallback(
            BatchDotProductTestSupport.DTypeCase dtypeCase, BatchDotProductFuzzCases.Case c, GemmKernel kernel) {
        BatchDotProductTestSupport.panamaBatchDotProductSupportsProductionDTypesWithoutFallback(dtypeCase, c, kernel);
    }
}
