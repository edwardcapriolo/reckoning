package io.teknek.reckoning.grace;

import com.fasterxml.jackson.databind.JsonNode;
import com.fasterxml.jackson.databind.ObjectMapper;
import io.teknek.reckoning.grace.models.TokenizerConfig;

import java.io.IOException;
import java.math.BigInteger;
import java.nio.file.Path;
import java.util.ArrayList;
import java.util.LinkedHashMap;
import java.util.List;
import java.util.Map;
import java.util.Optional;
import java.util.OptionalInt;
import java.util.SortedMap;
import java.util.TreeMap;

/** Generic Grace tokenizer for tiktoken mergeable-rank vocabularies. */
public class TiktokenTokenizer extends PreTrainedTokenizer {
    public static final String VOCAB_FILE_NAME = "tiktoken.model";
    protected final TiktokenBpeModel model;
    protected final Map<String, Integer> specialIds;
    private final Map<String, Integer> baseVocab;
    private final Map<Integer, String> baseIdToToken;

    protected TiktokenTokenizer(TiktokenBpeModel model, Map<String, Integer> specialIds,
                                SortedMap<Integer, AddedToken> addedTokens, TokenizerConfig config) {
        super(new LinkedHashMap<>(), Optional.of(config.modelMaxLength()), Optional.of(PaddingSide.RIGHT),
                Optional.of(TruncationSide.RIGHT), Optional.of(false), Optional.of(false), Optional.empty(),
                Optional.empty(), Optional.of(config), Optional.of(addedTokens));
        this.model = model;
        this.specialIds = Map.copyOf(specialIds);
        this.baseVocab = new LinkedHashMap<>();
        this.baseIdToToken = new LinkedHashMap<>();
        for (Map.Entry<Integer, byte[]> entry : model.tokenBytes().entrySet()) {
            String token = ByteLevelCodec.encodeBytes(entry.getValue());
            baseVocab.put(token, entry.getKey());
            baseIdToToken.put(entry.getKey(), token);
        }
    }

    public static TiktokenTokenizer fromPretrained(Path modelPath) {
        try {
            ObjectMapper mapper = new ObjectMapper();
            JsonNode configDocument = mapper.readTree(modelPath.resolve("tokenizer_config.json").toFile());
            Map<String, Integer> specials = new LinkedHashMap<>();
            SortedMap<Integer, AddedToken> added = new TreeMap<>();
            JsonNode decoder = configDocument.path("added_tokens_decoder");
            decoder.fields().forEachRemaining(entry -> {
                int id = Integer.parseInt(entry.getKey());
                JsonNode value = entry.getValue();
                String content = value.path("content").asText();
                specials.put(content, id);
                added.put(id, new AddedToken(content, value.path("single_word").asBoolean(false),
                        value.path("lstrip").asBoolean(false), value.path("rstrip").asBoolean(false),
                        value.path("special").asBoolean(false), value.path("normalized").asBoolean(!value.path("special").asBoolean(false))));
            });
            Map<String, String> specialMap = new LinkedHashMap<>();
            for (String attribute : PreTrainedTokenizerBase.SPECIAL_TOKEN_ATTRIBUTES) {
                JsonNode value = configDocument.get(attribute);
                if (value != null && value.isTextual()) {
                    specialMap.put(attribute, value.asText());
                }
            }
            List<String> additional = new ArrayList<>();
            configDocument.path("additional_special_tokens").forEach(value -> additional.add(value.asText()));
            String regex = configDocument.path("pretokenize_regex").asText(null);
            TiktokenBpeModel model = TiktokenBpeModel.load(modelPath.resolve(VOCAB_FILE_NAME),
                    new TiktokenRegexPreTokenizer(regex == null ? TiktokenRegexPreTokenizer.DEFAULT_PATTERN : regex));
            TokenizerConfig config = new TokenizerConfig(null, configDocument.path("tokenizer_class").asText(null),
                    configDocument.path("clean_up_tokenization_spaces").asBoolean(false),
                    configDocument.path("split_special_tokens").asBoolean(false),
                    BigInteger.valueOf(configDocument.path("model_max_length").asLong(Long.MAX_VALUE)),
                    PaddingSide.RIGHT, TruncationSide.RIGHT, specialMap, additional,
                    configDocument.path("add_bos_token").asBoolean(false),
                    configDocument.path("add_eos_token").asBoolean(false));
            return new TiktokenTokenizer(model, specials, added, config);
        } catch (IOException error) {
            throw new java.io.UncheckedIOException(error);
        }
    }

    public int[] encodeSegment(String text, boolean allowSpecialTokens) {
        List<Integer> ids = new ArrayList<>();
        int cursor = 0;
        while (cursor < text.length()) {
            String matched = null;
            int matchedId = -1;
            if (allowSpecialTokens) {
                for (Map.Entry<String, Integer> special : specialIds.entrySet()) {
                    if (text.startsWith(special.getKey(), cursor)
                            && (matched == null || special.getKey().length() > matched.length())) {
                        matched = special.getKey();
                        matchedId = special.getValue();
                    }
                }
            }
            if (matched != null) {
                ids.add(matchedId);
                cursor += matched.length();
                continue;
            }
            int next = text.length();
            if (allowSpecialTokens) {
                for (String special : specialIds.keySet()) {
                    int index = text.indexOf(special, cursor + 1);
                    if (index >= 0) {
                        next = Math.min(next, index);
                    }
                }
            }
            ids.addAll(model.encode(text.substring(cursor, next)));
            cursor = next;
        }
        return ids.stream().mapToInt(Integer::intValue).toArray();
    }

    @Override
    public Encoding encode(String text, EncodeOptions options) {
        int[] ids = encodeSegment(text, true);
        Encoding encoding = createEncoding(ids, ids.length);
        if (options.truncation() != null) {
            encoding = truncate(new TokenIds(encoding.inputIds()), options.truncation());
        }
        if (options.padding() != null) {
            encoding = pad(new TokenIds(encoding.inputIds()), options.padding());
        }
        return encoding;
    }

    @Override
    public Tokens tokenize(String text) {
        int[] ids = encodeSegment(text, false);
        String[] tokens = new String[ids.length];
        for (int i = 0; i < ids.length; i++) {
            tokens[i] = idToToken(ids[i]).orElseThrow();
        }
        return new Tokens(tokens);
    }

    @Override
    public String decode(TokenIds tokenIds, boolean skipSpecialTokens, boolean cleanUpTokenizationSpaces,
                         boolean spacesBetweenSpecialTokens, boolean useSourceTokenizer) {
        List<Integer> regular = new ArrayList<>();
        StringBuilder result = new StringBuilder();
        boolean previousSpecial = false;
        for (int id : tokenIds.asArray()) {
            String special = specialTokenForId(id);
            if (special != null) {
                if (!regular.isEmpty()) {
                    result.append(model.decode(regular));
                    regular.clear();
                }
                if (!skipSpecialTokens) {
                    if (spacesBetweenSpecialTokens && previousSpecial && !result.isEmpty()) {
                        result.append(' ');
                    }
                    result.append(special);
                }
                previousSpecial = true;
            } else {
                regular.add(id);
                previousSpecial = false;
            }
        }
        if (!regular.isEmpty()) {
            result.append(model.decode(regular));
        }
        return result.toString();
    }

    @Override
    public Optional<String> chatTemplate() {
        return Optional.empty();
    }

    @Override
    public int vocabSize() {
        return model.tokenBytes().size() + specialIds.size();
    }

    @Override
    protected Map<String, Integer> getBaseVocab() {
        return baseVocab;
    }

    @Override
    protected Map<Integer, String> getBaseIdToToken() {
        return baseIdToToken;
    }

    protected String specialTokenForId(int id) {
        for (Map.Entry<String, Integer> entry : specialIds.entrySet()) {
            if (entry.getValue() == id) {
                return entry.getKey();
            }
        }
        return null;
    }

    protected int specialId(String token) {
        Integer id = specialIds.get(token);
        if (id == null) {
            throw new IllegalStateException("Missing special token: " + token);
        }
        return id;
    }
}
