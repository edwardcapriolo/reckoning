package io.teknek.reckoning.model.bert;

import io.teknek.reckoning.DType;
import io.teknek.reckoning.model.AbstractModel;
import io.teknek.reckoning.model.AutoModelForSequenceClassification;
import io.teknek.reckoning.generator2.BertMLPBlock2;
import io.teknek.reckoning.safetensors.fetch.ModelFetcher;
import io.teknek.reckoning.tensor.TensorShape;
import io.teknek.reckoning.tensor2.Lighter;
import io.teknek.reckoning.tensor2.TensorRef;
import org.junit.jupiter.api.Test;

import java.lang.reflect.Field;

import static org.junit.jupiter.api.Assertions.assertEquals;

class XlmRobertaMlpProjectionParityIT {
    @Test
    void layerZeroMappedWeightsMatchDenseAndScalarProjection() throws Exception {
        ModelFetcher fetcher = new ModelFetcher("papluca", "xlm-roberta-base-language-detection")
                .withDownload(false);
        fetcher.maybeDownload();
        try (AbstractModel model = AutoModelForSequenceClassification.newBuilder(fetcher).build()) {
            Lighter lighter = model.getLighter();
            TensorRef intermediateWeight = field(field(field(model, "transformerBlocks2", Object[].class)[0],
                    "feedForward", BertMLPBlock2.class), "intermediateWeight", TensorRef.class);
            TensorRef outputWeight = field(field(field(model, "transformerBlocks2", Object[].class)[0],
                    "feedForward", BertMLPBlock2.class), "outputWeight", TensorRef.class);
            TensorRef input = lighter.allocate(DType.F32, TensorShape.of(2, 768));
            TensorRef mappedOutput = lighter.allocate(DType.F32, TensorShape.of(2, 3072));
            TensorRef denseWeight = lighter.allocate(DType.F32, intermediateWeight.shape());
            TensorRef denseOutput = lighter.allocate(DType.F32, mappedOutput.shape());
            try {
                fill(input);
                copy(intermediateWeight, denseWeight);
                project(lighter, mappedOutput, input, intermediateWeight);
                project(lighter, denseOutput, input, denseWeight);
                for (int row = 0; row < 2; row++) {
                    for (int column = 0; column < 3072; column++) {
                        assertEquals(denseOutput.get(row, column), mappedOutput.get(row, column), 1.0e-4f,
                                "mapped row=" + row + " column=" + column);
                        assertEquals(scalar(input, denseWeight, row, column), mappedOutput.get(row, column), 1.0e-3f,
                                "scalar row=" + row + " column=" + column);
                    }
                }

                try (TensorRef secondInput = lighter.allocate(DType.F32, TensorShape.of(2, 3072));
                     TensorRef mappedSecondOutput = lighter.allocate(DType.F32, TensorShape.of(2, 768));
                     TensorRef denseOutputWeight = lighter.allocate(DType.F32, outputWeight.shape());
                     TensorRef denseSecondOutput = lighter.allocate(DType.F32, TensorShape.of(2, 768))) {
                    fill(secondInput);
                    copy(outputWeight, denseOutputWeight);
                    project(lighter, mappedSecondOutput, secondInput, outputWeight);
                    project(lighter, denseSecondOutput, secondInput, denseOutputWeight);
                    for (int row = 0; row < 2; row++) {
                        for (int column = 0; column < 768; column++) {
                            assertEquals(denseSecondOutput.get(row, column), mappedSecondOutput.get(row, column),
                                    1.0e-4f, "second mapped row=" + row + " column=" + column);
                            assertEquals(scalar(secondInput, denseOutputWeight, row, column),
                                    mappedSecondOutput.get(row, column), 1.0e-3f,
                                    "second scalar row=" + row + " column=" + column);
                        }
                    }
                }
            } finally {
                input.close();
                mappedOutput.close();
                denseWeight.close();
                denseOutput.close();
            }
        }
    }

    private static void project(Lighter lighter, TensorRef output, TensorRef input, TensorRef weight) {
        for (int chunk = 0; chunk < output.shape().last(); chunk += 32) {
            int length = Math.min(32, output.shape().last() - chunk);
            lighter.dotProductRows(output, input, weight, 0, input.shape().last(), chunk, length, chunk);
        }
    }

    private static float scalar(TensorRef input, TensorRef weight, int row, int outputColumn) {
        float sum = 0.0f;
        for (int column = 0; column < input.shape().last(); column++) {
            sum += input.get(row, column) * weight.get(outputColumn, column);
        }
        return sum;
    }

    private static void fill(TensorRef tensor) {
        for (int row = 0; row < tensor.shape().first(); row++) {
            for (int column = 0; column < tensor.shape().last(); column++) {
                tensor.set(((row * 17 + column * 31) % 257 - 128) / 64.0f, row, column);
            }
        }
    }

    private static void copy(TensorRef source, TensorRef destination) {
        for (int row = 0; row < source.shape().first(); row++) {
            for (int column = 0; column < source.shape().last(); column++) {
                destination.set(source.get(row, column), row, column);
            }
        }
    }

    @SuppressWarnings("unchecked")
    private static <T> T field(Object target, String name, Class<T> type) throws Exception {
        Field field = null;
        Class<?> current = target.getClass();
        while (current != null && field == null) {
            try {
                field = current.getDeclaredField(name);
            } catch (NoSuchFieldException ignored) {
                current = current.getSuperclass();
            }
        }
        if (field == null) throw new NoSuchFieldException(name);
        field.setAccessible(true);
        return (T) field.get(target);
    }
}
