package io.teknek.reckoning.tensor2;

import org.junit.jupiter.api.Test;

import java.util.concurrent.ForkJoinPool;

class RuntimeParallelismTest {
    @Test
    void printsRuntimeProcessorsAndCommonPoolParallelism() {
        System.out.println("availableProcessors=" + Runtime.getRuntime().availableProcessors());
        System.out.println("commonPoolParallelism=" + ForkJoinPool.commonPool().getParallelism());
    }
}
