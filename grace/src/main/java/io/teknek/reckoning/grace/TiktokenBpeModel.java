package io.teknek.reckoning.grace;

import java.io.BufferedReader;
import java.io.IOException;
import java.io.Reader;
import java.nio.charset.StandardCharsets;
import java.nio.file.Files;
import java.nio.file.Path;
import java.util.ArrayList;
import java.util.Base64;
import java.util.HashMap;
import java.util.LinkedHashMap;
import java.util.List;
import java.util.Map;

/** Raw-byte BPE model compatible with tiktoken's mergeable-ranks file format. */
final class TiktokenBpeModel {
    private final Map<ByteKey, Integer> mergeableRanks;
    private final Map<Integer, byte[]> tokenBytes;
    private final PatternPreTokenizer preTokenizer;

    private TiktokenBpeModel(Map<ByteKey, Integer> mergeableRanks, PatternPreTokenizer preTokenizer) {
        this.mergeableRanks = Map.copyOf(mergeableRanks);
        this.tokenBytes = new HashMap<>(mergeableRanks.size());
        for (Map.Entry<ByteKey, Integer> entry : mergeableRanks.entrySet()) {
            tokenBytes.put(entry.getValue(), entry.getKey().bytes());
        }
        this.preTokenizer = preTokenizer;
    }

    static TiktokenBpeModel load(Path path, PatternPreTokenizer preTokenizer) throws IOException {
        try (BufferedReader reader = Files.newBufferedReader(path, StandardCharsets.US_ASCII)) {
            return load(reader, preTokenizer);
        }
    }

    static TiktokenBpeModel load(Reader source, PatternPreTokenizer preTokenizer) throws IOException {
        Map<ByteKey, Integer> ranks = new LinkedHashMap<>();
        try (BufferedReader reader = source instanceof BufferedReader buffered ? buffered : new BufferedReader(source)) {
            String line;
            while ((line = reader.readLine()) != null) {
                if (line.isBlank()) {
                    continue;
                }
                String[] fields = line.trim().split("\\s+");
                if (fields.length != 2) {
                    throw new IOException("Invalid tiktoken BPE line: " + line);
                }
                byte[] token;
                try {
                    token = Base64.getDecoder().decode(fields[0]);
                } catch (IllegalArgumentException error) {
                    throw new IOException("Invalid base64 tiktoken token", error);
                }
                ranks.put(new ByteKey(token), Integer.parseInt(fields[1]));
            }
        }
        return new TiktokenBpeModel(ranks, preTokenizer);
    }

    List<Integer> encode(String text) {
        List<Integer> result = new ArrayList<>();
        for (String piece : preTokenizer.split(text)) {
            if (!piece.isEmpty()) {
                result.addAll(encodePiece(piece));
            }
        }
        return result;
    }

    String decode(List<Integer> ids) {
        java.io.ByteArrayOutputStream bytes = new java.io.ByteArrayOutputStream();
        for (int id : ids) {
            byte[] token = tokenBytes.get(id);
            if (token == null) {
                throw new IllegalArgumentException("Unknown tiktoken token id: " + id);
            }
            bytes.writeBytes(token);
        }
        return bytes.toString(StandardCharsets.UTF_8);
    }

    Map<Integer, byte[]> tokenBytes() {
        return Map.copyOf(tokenBytes);
    }

    private List<Integer> encodePiece(String piece) {
        byte[] bytes = piece.getBytes(StandardCharsets.UTF_8);
        List<ByteKey> symbols = new ArrayList<>(bytes.length);
        for (byte value : bytes) {
            symbols.add(new ByteKey(new byte[]{value}));
        }

        while (symbols.size() > 1) {
            int bestRank = Integer.MAX_VALUE;
            int bestIndex = -1;
            for (int index = 0; index + 1 < symbols.size(); index++) {
                ByteKey pair = symbols.get(index).concat(symbols.get(index + 1));
                Integer rank = mergeableRanks.get(pair);
                if (rank != null && rank < bestRank) {
                    bestRank = rank;
                    bestIndex = index;
                }
            }
            if (bestIndex < 0) {
                break;
            }
            List<ByteKey> merged = new ArrayList<>(symbols.size() - 1);
            for (int index = 0; index < symbols.size(); index++) {
                if (index == bestIndex) {
                    merged.add(symbols.get(index).concat(symbols.get(index + 1)));
                    index++;
                } else {
                    merged.add(symbols.get(index));
                }
            }
            symbols = merged;
        }

        List<Integer> result = new ArrayList<>(symbols.size());
        for (ByteKey symbol : symbols) {
            Integer rank = mergeableRanks.get(symbol);
            if (rank == null) {
                throw new IllegalStateException("tiktoken vocabulary has no rank for byte sequence");
            }
            result.add(rank);
        }
        return result;
    }

    interface PatternPreTokenizer {
        List<String> split(String text);
    }

    record ByteKey(byte[] bytes) {
        ByteKey {
            bytes = bytes.clone();
        }

        ByteKey concat(ByteKey other) {
            byte[] joined = new byte[bytes.length + other.bytes.length];
            System.arraycopy(bytes, 0, joined, 0, bytes.length);
            System.arraycopy(other.bytes, 0, joined, bytes.length, other.bytes.length);
            return new ByteKey(joined);
        }

        @Override
        public boolean equals(Object other) {
            return other instanceof ByteKey key && java.util.Arrays.equals(bytes, key.bytes);
        }

        @Override
        public int hashCode() {
            return java.util.Arrays.hashCode(bytes);
        }
    }
}
