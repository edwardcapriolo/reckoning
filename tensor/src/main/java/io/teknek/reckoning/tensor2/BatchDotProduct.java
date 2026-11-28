package io.teknek.reckoning.tensor2;

public class BatchDotProduct {
    private TensorRef result;
    private TensorRef a;
    private TensorRef b;
    private int aRowOffset;
    private int aColumnOffset;
    private int bColumnOffset;
    private int columnLength;
    private int resultRowOffset;
    private int bRowOffset;
    private int rowChunkSize;
    private int tileSize;
    private GemmKernel kernel = GemmKernel.BATCH;
    private Threading threading = Threading.NONE;

    public BatchDotProduct result(TensorRef result) {
        this.result = result;
        return this;
    }

    public BatchDotProduct a(TensorRef a) {
        this.a = a;
        return this;
    }

    public BatchDotProduct b(TensorRef b) {
        this.b = b;
        return this;
    }

    public BatchDotProduct aRowOffset(int aRowOffset) {
        this.aRowOffset = aRowOffset;
        return this;
    }

    public BatchDotProduct aColumnOffset(int aColumnOffset) {
        this.aColumnOffset = aColumnOffset;
        return this;
    }

    public BatchDotProduct bColumnOffset(int bColumnOffset) {
        this.bColumnOffset = bColumnOffset;
        return this;
    }

    public BatchDotProduct columnLength(int columnLength) {
        this.columnLength = columnLength;
        return this;
    }

    public BatchDotProduct resultRowOffset(int resultRowOffset) {
        this.resultRowOffset = resultRowOffset;
        return this;
    }

    public BatchDotProduct bRowOffset(int bRowOffset) {
        this.bRowOffset = bRowOffset;
        return this;
    }

    public BatchDotProduct rowChunkSize(int rowChunkSize) {
        this.rowChunkSize = rowChunkSize;
        return this;
    }

    /** Sets the output-row tile size. This option is valid only for TILED kernels. */
    public BatchDotProduct tileSize(int tileSize) {
        if (kernel != GemmKernel.TILED) {
            throw new IllegalStateException("tileSize is only valid for TILED kernels");
        }
        if (tileSize <= 0) throw new IllegalArgumentException("tileSize must be > 0");
        this.tileSize = tileSize;
        return this;
    }

    public BatchDotProduct kernel(GemmKernel kernel) {
        kernel = java.util.Objects.requireNonNull(kernel, "kernel");
        if (kernel != GemmKernel.TILED && tileSize != 0) {
            throw new IllegalStateException("tileSize is only valid for TILED kernels");
        }
        this.kernel = kernel;
        return this;
    }

    public BatchDotProduct threading(Threading threading) {
        this.threading = java.util.Objects.requireNonNull(threading, "threading");
        return this;
    }

    TensorRef result() {
        return result;
    }

    TensorRef a() {
        return a;
    }

    TensorRef b() {
        return b;
    }

    int aRowOffset() {
        return aRowOffset;
    }

    int aColumnOffset() {
        return aColumnOffset;
    }

    int bColumnOffset() {
        return bColumnOffset;
    }

    int columnLength() {
        return columnLength;
    }

    int resultRowOffset() {
        return resultRowOffset;
    }

    int bRowOffset() {
        return bRowOffset;
    }

    int rowChunkSize() {
        return rowChunkSize;
    }

    int tileSize() {
        return tileSize == 0 ? 256 : tileSize;
    }

    boolean hasExplicitTileSize() {
        return tileSize != 0;
    }

    GemmKernel kernel() {
        return kernel;
    }

    Threading threading() {
        return threading;
    }
    BatchDotProduct withExecution(GemmKernel kernel, Threading threading) {
        return new BatchDotProduct()
                .result(result)
                .a(a)
                .b(b)
                .aRowOffset(aRowOffset)
                .aColumnOffset(aColumnOffset)
                .bColumnOffset(bColumnOffset)
                .columnLength(columnLength)
                .resultRowOffset(resultRowOffset)
                .bRowOffset(bRowOffset)
                .rowChunkSize(rowChunkSize)
                .kernel(kernel)
                .threading(threading);
    }

    BatchDotProduct withRowRange(int rowStart, int rowCount, GemmKernel kernel) {
        return new BatchDotProduct()
                .result(result)
                .a(a)
                .b(b)
                .aRowOffset(aRowOffset)
                .aColumnOffset(aColumnOffset)
                .bColumnOffset(bColumnOffset)
                .columnLength(columnLength)
                .resultRowOffset(resultRowOffset)
                .bRowOffset(rowStart)
                .rowChunkSize(rowCount)
                .kernel(kernel)
                .threading(Threading.PROVIDER);
    }
}
