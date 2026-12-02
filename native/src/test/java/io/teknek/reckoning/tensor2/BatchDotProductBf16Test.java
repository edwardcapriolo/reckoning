package io.teknek.reckoning.tensor2;

import org.junit.jupiter.api.Disabled;
import org.junit.jupiter.params.ParameterizedTest;
import org.junit.jupiter.params.provider.MethodSource;

@Disabled("Exhaustive BF16 provider matrix is too slow for the default test suite")
class BatchDotProductBf16Test {
    @ParameterizedTest(name = "bf16 output {0}")
    @MethodSource("io.teknek.reckoning.tensor2.BatchDotProductTestSupport#bf16OutputCases")
    void panamaBf16Bf16Bf16MatchesNaive(BatchDotProductFuzzCases.Case c, GemmKernel kernel) {
        BatchDotProductTestSupport.panamaBf16Bf16Bf16MatchesNaive(c, kernel);
    }

    @ParameterizedTest(name = "row bf16 output {0} {1}")
    @MethodSource("io.teknek.reckoning.tensor2.BatchDotProductTestSupport#rowBf16Candidates")
    void rowBf16Bf16Bf16MatchesNaive(BatchDotProductFuzzCases.Case c,
            BatchDotProductTestSupport.Candidate candidate, GemmKernel kernel) {
        BatchDotProductTestSupport.rowBf16Bf16Bf16MatchesNaive(c, candidate, kernel);
    }
}
