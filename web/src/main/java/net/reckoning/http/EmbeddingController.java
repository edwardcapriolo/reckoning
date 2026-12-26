package net.reckoning.http;

import io.teknek.reckoning.embedding.DimensionAwareEmbedding;
import io.teknek.reckoning.embedding.PoolingType;
import io.teknek.reckoning.model.AbstractModel;
import io.teknek.reckoning.model.CreateEmbeddingRequest;
import io.teknek.reckoning.model.CreateEmbeddingResponse;
import io.teknek.reckoning.model.Embedding;
import org.springframework.beans.factory.annotation.Autowired;
import org.springframework.beans.factory.annotation.Qualifier;
import org.springframework.web.bind.annotation.RequestBody;
import org.springframework.web.bind.annotation.RequestMapping;
import org.springframework.web.bind.annotation.RequestMethod;
import org.springframework.web.bind.annotation.RestController;
import org.springframework.http.HttpStatus;
import org.springframework.web.server.ResponseStatusException;

import java.math.BigDecimal;
import java.util.ArrayList;
import java.util.List;
import java.util.Map;
import java.util.Optional;

@RestController
public class EmbeddingController {

    @Autowired
    @Qualifier("embeddingModels")
    private Map<MultiModelConfig, AbstractModel> models;

    public EmbeddingController(@Qualifier("embeddingModels") Map<MultiModelConfig, AbstractModel> models){
        this.models = models;
    }

    private Optional<Map.Entry<MultiModelConfig, AbstractModel>> findModel(String name){
        return models.entrySet().stream()
                .filter(x-> x.getKey().getModelName()
                        .equalsIgnoreCase(name)).findFirst();
    }

    @RequestMapping(method = RequestMethod.POST, value="/embeddings", produces =  { "application/json" }, consumes = { "application/json" })
    public CreateEmbeddingResponse createEmbedding(@RequestBody CreateEmbeddingRequest request){
        Optional<Map.Entry<MultiModelConfig, AbstractModel>> z = findModel(request.getModel().getString());
        if (z.isEmpty()){
            throw new RuntimeException("model not found " + request.getModel());
        }
        AbstractModel model = z.get().getValue();
        float[] result;
        try {
            if (request.getDimensions() != null) {
                DimensionAwareEmbedding dimensionAware = model.dimensionAwareEmbedding().orElseThrow(
                        () -> new ResponseStatusException(HttpStatus.BAD_REQUEST,
                                "Model does not support dimension-aware embeddings"));
                result = dimensionAware.embed(request.getInput().getString(), request.getDimensions());
            } else {
                result = model.embed(request.getInput().getString(), PoolingType.AVG);
            }
        } catch (IllegalArgumentException e) {
            throw new ResponseStatusException(HttpStatus.BAD_REQUEST, e.getMessage(), e);
        }
        List<BigDecimal> resultAsB = new ArrayList<>();
        for (float f: result){
            resultAsB.add(new BigDecimal(f));
        }
        CreateEmbeddingResponse resp = new CreateEmbeddingResponse();
        Embedding e = new Embedding().index(0).embedding(resultAsB);
        resp.addDataItem(e);
        return resp;
    }
}
