package com.example.moodnn;

import java.util.*;
import java.util.stream.Collectors;

public class TfidfVectorizer {
    private final Tokenizer tokenizer;
    private final int maxVocabSize;

    private Map<String, Integer> vocab = new HashMap<>();
    private List<String> indexToToken = new ArrayList<>();
    private double[] idf;

    public TfidfVectorizer(Tokenizer tokenizer, int maxVocabSize) {
        this.tokenizer = tokenizer;
        this.maxVocabSize = maxVocabSize;
    }

    public void fit(List<String> texts) {
        Map<String, Integer> termFreq = new HashMap<>();
        Map<String, Integer> docFreq = new HashMap<>();

        for (String text : texts) {
            List<String> tokens = tokenizer.tokenize(text);
            Set<String> unique = new HashSet<>(tokens);

            for (String token : tokens) {
                termFreq.merge(token, 1, Integer::sum);
            }
            for (String token : unique) {
                docFreq.merge(token, 1, Integer::sum);
            }
        }

        List<String> topTokens = termFreq.entrySet()
                .stream()
                .sorted((a, b) -> Integer.compare(b.getValue(), a.getValue()))
                .limit(maxVocabSize)
                .map(Map.Entry::getKey)
                .collect(Collectors.toList());

        vocab = new HashMap<>();
        indexToToken = new ArrayList<>();

        for (int i = 0; i < topTokens.size(); i++) {
            vocab.put(topTokens.get(i), i);
            indexToToken.add(topTokens.get(i));
        }

        idf = new double[indexToToken.size()];
        int nDocs = texts.size();

        for (int i = 0; i < indexToToken.size(); i++) {
            String token = indexToToken.get(i);
            int df = docFreq.getOrDefault(token, 0);
            idf[i] = Math.log((1.0 + nDocs) / (1.0 + df)) + 1.0;
        }
    }

    public double[] transform(String text) {
        List<String> tokens = tokenizer.tokenize(text);
        double[] vector = new double[indexToToken.size()];
        if (tokens.isEmpty()) return vector;

        Map<Integer, Integer> counts = new HashMap<>();
        int total = 0;

        for (String token : tokens) {
            Integer idx = vocab.get(token);
            if (idx != null) {
                counts.merge(idx, 1, Integer::sum);
                total++;
            }
        }

        if (total == 0) return vector;

        for (Map.Entry<Integer, Integer> entry : counts.entrySet()) {
            int idx = entry.getKey();
            double tf = (double) entry.getValue() / total;
            vector[idx] = tf * idf[idx];
        }

        return vector;
    }

    public int size() {
        return indexToToken.size();
    }
}
