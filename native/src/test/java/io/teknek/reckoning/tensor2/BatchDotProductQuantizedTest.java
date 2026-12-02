package io.teknek.reckoning.tensor2;

import org.junit.jupiter.params.ParameterizedTest;
import org.junit.jupiter.params.provider.MethodSource;

class BatchDotProductQuantizedTest {
    @ParameterizedTest(name = "shared i8-q4 {0} {1}")
    @MethodSource("io.teknek.reckoning.tensor2.BatchDotProductTestSupport#sharedI8Q4CasesAndCandidates")
    void sharedI8Q4CasesMatchAcrossTensor2Providers(BatchDotProductFuzzCases.Case c,
            BatchDotProductTestSupport.Candidate candidate, GemmKernel kernel) {
        BatchDotProductTestSupport.sharedI8Q4CasesMatchAcrossTensor2Providers(c, candidate, kernel);
    }

    @ParameterizedTest(name = "q8 {0} {1}")
    @MethodSource("io.teknek.reckoning.tensor2.BatchDotProductTestSupport#q8CasesAndCandidates")
    void batchDotProductF32Q8MatchesNaiveLighter(BatchDotProductFuzzCases.Case c,
            BatchDotProductTestSupport.Candidate candidate, GemmKernel kernel) {
        BatchDotProductTestSupport.batchDotProductF32Q8MatchesNaiveLighter(c, candidate, kernel);
    }
}
