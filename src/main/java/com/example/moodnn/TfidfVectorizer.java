package com.example.moodnn;

import java.util.*;
import java.util.stream.Collectors;

public class TfidfVectorizer {
    private final Tokenizer tokenizer = new Tokenizer();
    private final int maxVocabSize;
    private LinkedHashMap<String, Double> vocabulary = new LinkedHashMap<>();

    public TfidfVectorizer(int maxVocabSize) {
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

        vocabulary = new LinkedHashMap<>();

        int nDocs = texts.size();

        for (String token : topTokens) {
            int df = docFreq.getOrDefault(token, 0);
            double idf = Math.log((1.0 + nDocs) / (1.0 + df)) + 1.0;
            vocabulary.put(token, idf);
        }
    }

    public double[] transform(String text) {
        List<String> tokens = tokenizer.tokenize(text);
        double[] vector = new double[vocabulary.size()];
        if (tokens.isEmpty()) return vector;

        Map<String, Integer> counts = new HashMap<>();
        int total = 0;

        for (String token : tokens) {
            if (vocabulary.containsKey(token)) {
                counts.merge(token, 1, Integer::sum);
                total++;
            }
        }

        if (total == 0) return vector;

        int i = 0;
        for (Map.Entry<String, Double> entry : vocabulary.entrySet()) {
            Integer count = counts.get(entry.getKey());
            if (count != null) {
                vector[i] = ((double) count / total) * entry.getValue();
            }
            i++;
        }

        return vector;
    }

    public int size() {
        return vocabulary.size();
    }
}
