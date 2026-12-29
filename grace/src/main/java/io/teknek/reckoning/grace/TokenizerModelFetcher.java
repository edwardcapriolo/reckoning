package io.teknek.reckoning.grace;

import io.teknek.reckoning.safetensors.fetch.ModelFetcher;

import java.io.File;
import java.util.ArrayList;
import java.util.List;

public class TokenizerModelFetcher extends ModelFetcher {

    public TokenizerModelFetcher(String owner, String name) {
        super(owner, name);
    }

    public TokenizerModelFetcher(String owner, String name, String token){
        super(owner, name, token);
    }

    public File maybeDownload(){
        return super.maybeDownload(ModelFetcher.FetchPolicy.TOKENIZER_ONLY);
    }

    @Override
    protected List<String> filesToDownload(List<String> allFiles, boolean downloadWeights) {
        List<String> tensorFiles = new ArrayList<>();
        for (String currFile : allFiles) {
            String f = currFile.toLowerCase();
            if (!f.equals("tokenizer-compat") && !f.startsWith("tokenizer-compat/")
                    && (f.contains("tokenizer") || f.equals(TiktokenTokenizer.VOCAB_FILE_NAME)
                    || f.equals("encoding_qwen4.py")
                    || f.equals("tokenization_qwen4.py") || f.contains("merges") || f.contains("vocab")
                    || f.equals("config.json") || f.equals("chat_template.jinja"))) {
                tensorFiles.add(currFile);
            }
        }
        return tensorFiles;
    }

}
