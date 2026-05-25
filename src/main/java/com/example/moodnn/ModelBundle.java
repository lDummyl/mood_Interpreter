package com.example.moodnn;

import java.util.*;

public class ModelBundle {
    private final TfidfVectorizer vectorizer;
    private final NeuralNetwork network;
    private final Map<String, Integer> labelToIndex;
    private final List<String> indexToLabel;

    public ModelBundle(TfidfVectorizer vectorizer,
                       NeuralNetwork network,
                       Map<String, Integer> labelToIndex,
                       List<String> indexToLabel) {
        this.vectorizer = vectorizer;
        this.network = network;
        this.labelToIndex = labelToIndex;
        this.indexToLabel = indexToLabel;
    }

    public Prediction predict(String text) {
        double[] x = vectorizer.transform(text);
        double[] probs = network.predictProba(x);

        int best = 0;
        for (int i = 1; i < probs.length; i++) {
            if (probs[i] > probs[best]) best = i;
        }

        return new Prediction(indexToLabel.get(best), probs[best], probs);
    }

    public int encodeLabel(String label) {
        Integer idx = labelToIndex.get(label);
        if (idx == null) {
            throw new IllegalArgumentException("Unknown label: " + label);
        }
        return idx;
    }

    public record Prediction(String label, double confidence, double[] probabilities) {}
}
