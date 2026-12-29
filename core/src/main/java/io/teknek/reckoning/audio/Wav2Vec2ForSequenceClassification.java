package io.teknek.reckoning.audio;

import io.dropwizard.metrics5.MetricRegistry;
import io.teknek.reckoning.DType;
import io.teknek.reckoning.generator.EmbedInput;
import io.teknek.reckoning.grace.PreTrainedTokenizer;
import io.teknek.reckoning.math.WrappedForkJoinPool;
import io.teknek.reckoning.model.AbstractModel;
import io.teknek.reckoning.model.ModelInputName;
import io.teknek.reckoning.model.tensorparallel.TensorParallelCollectives;
import io.teknek.reckoning.model.tensorparallel.TensorParallelContext;
import io.teknek.reckoning.safetensors.Config;
import io.teknek.reckoning.safetensors.WeightLoader;
import io.teknek.reckoning.tensor.KvBufferCacheSettings;
import io.teknek.reckoning.tensor2.Lighter;
import io.teknek.reckoning.toolcallparser.ToolCallParser;

import java.util.Map;
import java.util.Optional;

public class Wav2Vec2ForSequenceClassification extends AbstractModel
        implements AudioClassifier{


    protected Wav2Vec2ForSequenceClassification(InferenceType inferenceType, Config c, WeightLoader w, PreTrainedTokenizer t, DType workingMemoryDType, DType workingQType, Optional<DType> modelQType, MetricRegistry metricRegistry, KvBufferCacheSettings kvBufferCacheSettings, ToolCallParser toolCallParser, WrappedForkJoinPool pool, TensorParallelContext tensorParallelContext, TensorParallelCollectives tensorParallelCollectives, Optional<DType> outputHeadQuantization, Lighter lighter) {
        super(inferenceType, c, w, t, workingMemoryDType, workingQType, modelQType, metricRegistry, kvBufferCacheSettings, toolCallParser, pool, tensorParallelContext, tensorParallelCollectives, outputHeadQuantization, lighter);
    }

    @Override
    public ModelInputName getMainInputName() {
        return ModelInputName.INPUT_VALUES;
    }

    @Override
    protected EmbedInput loadInputWeights() {
        return null;
    }

    @Override
    public Map<String, Float> classify(AudioInput input) {
        return Map.of();
    }
}
