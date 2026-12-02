package io.teknek.reckoning.tensor2;

import org.junit.jupiter.params.ParameterizedTest;
import org.junit.jupiter.params.provider.MethodSource;

class BatchDotProductDenseTest {
    @ParameterizedTest(name = "{0} {1}")
    @MethodSource("io.teknek.reckoning.tensor2.BatchDotProductTestSupport#casesAndCandidates")
    void batchDotProductMatchesNaiveLighter(BatchDotProductFuzzCases.Case c,
            BatchDotProductTestSupport.Candidate candidate, GemmKernel kernel) {
        BatchDotProductTestSupport.batchDotProductMatchesNaiveLighter(c, candidate, kernel);
    }
}
