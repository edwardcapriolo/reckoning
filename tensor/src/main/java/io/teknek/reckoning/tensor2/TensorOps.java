package io.teknek.reckoning.tensor2;

import io.teknek.dysfx.Either;

public interface TensorOps {
       default Either<OpSupport, Void> conv1d(Conv1D operation) {
            return Either.Left(OpSupport.Unsupported);
       }

      default Either<OpSupport, Void> sigmoid(TensorRef target) {
            return Either.Left(OpSupport.Unsupported);
      }

      default Either<OpSupport, Void> softplus(Softplus operation) {
            return Either.Left(OpSupport.Unsupported);
      }

      default Either<OpSupport, Void> headwiseMultiply(HeadwiseMultiply operation) {
           return Either.Left(OpSupport.Unsupported);
      }

     default Either<OpSupport, Void> sum(TensorRef input, int row, int offset, int length, TensorRef output) {
          return Either.Left(OpSupport.Unsupported);
     }

      default Either<OpSupport, Void> exp(TensorRef input, TensorRef output, int offset, int length) {
           return Either.Left(OpSupport.Unsupported);
      }

      default Either<OpSupport, Void> neg(TensorRef input, TensorRef output) {
           return Either.Left(OpSupport.Unsupported);
      }

      default Either<OpSupport, Void> max(TensorRef input, int row, int offset, int length, TensorRef output) {
           return Either.Left(OpSupport.Unsupported);
      }

      /** Writes max(dim, keepdim) values and zero-based first-maximum indices to the operation outputs. */
      default Either<OpSupport, Void> maxReduction(MaxReduction operation) {
           return Either.Left(OpSupport.Unsupported);
      }

      /** Out-of-place broadcast subtraction for a last-axis row value. */
      default Either<OpSupport, Void> subtract(Subtract operation) {
           return Either.Left(OpSupport.Unsupported);
      }

      /** Out-of-place elementwise multiplication with broadcast inputs. */
      default Either<OpSupport, Void> multiply(Multiply operation) {
           return Either.Left(OpSupport.Unsupported);
      }

      /** Out-of-place elementwise addition with broadcast inputs. */
      default Either<OpSupport, Void> add(Add operation) {
           return Either.Left(OpSupport.Unsupported);
      }

      /** F32-computation softmax over the final tensor dimension. */
      default Either<OpSupport, Void> softmax(Softmax operation) {
           return Either.Left(OpSupport.Unsupported);
      }

     default Either<OpSupport, Void> argMax(TensorRef input, TensorRef output, int offset, int length) {
          return Either.Left(OpSupport.Unsupported);
     }

      default Either<OpSupport, Void> accumulate(TensorRef a, TensorRef b, int offset, int length) {
           return Either.Left(OpSupport.Unsupported);
      }

      default Either<OpSupport, Void> accumulate(TensorRef a, TensorRef b, int offset, int length,
              Threading threading) {
           return accumulate(a, b, offset, length);
      }

     Either<OpSupport, Void> multiplyAccumulate(TensorRef a, TensorRef b, int offset, int length);

       default Either<OpSupport, Void> reshape(TensorRef input, TensorRef output) {
            return Either.Left(OpSupport.Unsupported);
       }

       default Either<OpSupport, Void> reshape(TensorRef input, TensorRef output, Threading threading) {
            return reshape(input, output);
       }

      /** Gathers vocabulary rows and applies a scalar while allowing dtype conversion at the provider boundary. */
      default Either<OpSupport, Void> gatherRowsScale(TensorRef output, TensorRef embeddings,
              int[] inputIds, float scale) {
           return Either.Left(OpSupport.Unsupported);
      }

     default Either<OpSupport, Void> batchDotProduct(BatchDotProduct operation) {
          return Either.Left(OpSupport.Unsupported);
     }

     default Either<OpSupport, Void> dotProductRows(TensorRef output, TensorRef input, TensorRef weights,
             int inputStart, int inputLength, int weightRowStart, int weightRowCount, int outputColumnStart) {
          return dotProductRows(output, input, weights, inputStart, inputStart, inputLength, weightRowStart,
                  weightRowCount, outputColumnStart);
     }

       default Either<OpSupport, Void> dotProductRows(TensorRef output, TensorRef input, TensorRef weights,
               int inputColumnStart, int weightColumnStart, int columnLength, int weightRowStart,
               int weightRowCount, int outputColumnStart) {
            return Either.Left(OpSupport.Unsupported);
       }

       default Either<OpSupport, Void> dotProductRows(TensorRef output, TensorRef input, TensorRef weights,
               int inputColumnStart, int weightColumnStart, int columnLength, int weightRowStart,
               int weightRowCount, int outputColumnStart, Threading threading) {
            return dotProductRows(output, input, weights, inputColumnStart, weightColumnStart, columnLength,
                    weightRowStart, weightRowCount, outputColumnStart);
       }

       default Either<OpSupport, Void> dotProductRows(TensorRef output, TensorRef input, TensorRef weights,
               int inputColumnStart, int weightColumnStart, int columnLength, int weightRowStart,
               int weightRowCount, int outputColumnStart, GemmKernel kernel, Threading threading) {
            if (kernel == GemmKernel.BATCH) {
                return dotProductRows(output, input, weights, inputColumnStart, weightColumnStart, columnLength,
                        weightRowStart, weightRowCount, outputColumnStart);
            }
            Either<OpSupport, Void> outcome = batchDotProduct(new BatchDotProduct()
                    .result(output)
                    .a(input)
                    .b(weights)
                    .aColumnOffset(inputColumnStart)
                    .bColumnOffset(weightColumnStart)
                    .columnLength(columnLength)
                    .resultRowOffset(outputColumnStart - weightRowStart)
                    .bRowOffset(weightRowStart)
                    .rowChunkSize(weightRowCount)
                    .kernel(kernel)
                    .threading(threading));
            return outcome.isRight()
                    ? outcome
                    : dotProductRows(output, input, weights, inputColumnStart, weightColumnStart, columnLength,
                    weightRowStart, weightRowCount, outputColumnStart, threading);
       }

      /** Provider-level paired projection; providers without a fused path remain unsupported. */
      default Either<OpSupport, Void> dotProductBatchChunk(DotProductBatchChunk operation) {
           return Either.Left(OpSupport.Unsupported);
      }

      default boolean supportsDotProductBatchChunk(DotProductBatchChunk operation) {
           return false;
      }


       Either<OpSupport, Void> scale(float factor, TensorRef target, int offset, int length);

       default Either<OpSupport, Void> scale(float factor, TensorRef target, int offset, int length,
               Threading threading) {
            return scale(factor, target, offset, length);
       }

      /** Multiplies every element of a contiguous 2D tensor by one scalar. */
      default Either<OpSupport, Void> multiplyAll(float factor, TensorRef target) {
           return Either.Left(OpSupport.Unsupported);
      }

     default Either<OpSupport, Void> saxpy(float alpha, TensorRef x, TensorRef y,
             int xOffset, int yOffset, int length) {
          return Either.Left(OpSupport.Unsupported);
     }

     default Either<OpSupport, Void> saxpy(TensorRef alpha, TensorRef x, TensorRef y,
             int xOffset, int yOffset, int length, int alphaOffset, int xRowOffset, int batchSize) {
          return Either.Left(OpSupport.Unsupported);
     }
}
