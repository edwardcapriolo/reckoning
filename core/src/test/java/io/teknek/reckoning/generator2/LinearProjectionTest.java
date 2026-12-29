package io.teknek.reckoning.generator2;

import io.dropwizard.metrics5.MetricRegistry;
import io.teknek.reckoning.DType;
import io.teknek.reckoning.model.AbstractModel;
import io.teknek.reckoning.tensor.TensorDisplayUtil;
import io.teknek.reckoning.tensor.TensorShape;
import io.teknek.reckoning.tensor2.Lighter;
import io.teknek.reckoning.tensor2.TensorRef;
import io.teknek.reckoning.tensor2.TensorRefBackedTensor;
import org.junit.jupiter.api.Test;
import org.mockito.Mockito;

import static org.junit.jupiter.api.Assertions.assertEquals;

class LinearProjectionTest {
    @Test
    void rank3ProjectionPreservesBatchAndSequenceDimensions() {
        Lighter lighter = new Lighter(new MetricRegistry());
        AbstractModel model = Mockito.mock(AbstractModel.class);
        Mockito.when(model.getLighter()).thenReturn(lighter);
        Mockito.when(model.makeDenseTensorRef(Mockito.anyInt(), Mockito.anyInt()))
                .thenAnswer(invocation -> lighter.allocate(DType.F32,
                        TensorShape.of(invocation.getArgument(0), invocation.getArgument(1))));

        try (TensorRef weight = lighter.allocate(DType.F32, TensorShape.of(3, 2));
             TensorRef input = lighter.allocate(DType.F32, TensorShape.of(2, 2, 2))) {
            weight.set(1.0f, 0, 0);
            weight.set(0.0f, 0, 1);
            weight.set(0.0f, 1, 0);
            weight.set(1.0f, 1, 1);
            weight.set(1.0f, 2, 0);
            weight.set(1.0f, 2, 1);

            setInputRow(input, 0, 0, 1.0f, 2.0f);
            setInputRow(input, 0, 1, 3.0f, 4.0f);
            setInputRow(input, 1, 0, -1.0f, 5.0f);
            setInputRow(input, 1, 1, 2.0f, -2.0f);

            assertEquals(String.join("\n",
                    "###plane[0]",
                    "[0][0][0]=  1.0000 [0][0][1]=  2.0000 ",
                    "[0][1][0]=  3.0000 [0][1][1]=  4.0000 ",
                    "###plane[1]",
                    "[1][0][0]= -1.0000 [1][0][1]=  5.0000 ",
                    "[1][1][0]=  2.0000 [1][1][1]= -2.0000 ",
                    ""), TensorDisplayUtil.pretty3dDisplayAll(new TensorRefBackedTensor(input)));

            LinearProjection projection = new LinearProjection(model, weight, 2, 3, "test");
            try (TensorRef output = projection.forward(input)) {
                assertEquals(TensorShape.of(2, 2, 3), output.shape());
                assertEquals(String.join("\n",
                        "###plane[0]",
                        "[0][0][0]=  1.0000 [0][0][1]=  2.0000 [0][0][2]=  3.0000 ",
                        "[0][1][0]=  3.0000 [0][1][1]=  4.0000 [0][1][2]=  7.0000 ",
                        "###plane[1]",
                        "[1][0][0]= -1.0000 [1][0][1]=  5.0000 [1][0][2]=  4.0000 ",
                        "[1][1][0]=  2.0000 [1][1][1]= -2.0000 [1][1][2]=  0.0000 ",
                        ""), TensorDisplayUtil.pretty3dDisplayAll(new TensorRefBackedTensor(output)));
            }
        }
    }

    private static void setInputRow(TensorRef input, int batch, int sequence, float first, float second) {
        input.set(first, batch, sequence, 0);
        input.set(second, batch, sequence, 1);
    }
}
