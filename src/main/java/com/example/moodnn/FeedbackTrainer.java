package com.example.moodnn;

import java.io.BufferedWriter;
import java.io.IOException;
import java.nio.charset.StandardCharsets;
import java.nio.file.Files;
import java.nio.file.Path;
import java.nio.file.StandardOpenOption;
import java.util.Map;

public class FeedbackTrainer {
    private static final int STEPS = 8;

    private final TfidfVectorizer vectorizer;
    private final NeuralNetwork network;
    private final boolean enabled;
    private final double learningRate;
    private final Path feedbackPath;

    public FeedbackTrainer(TfidfVectorizer vectorizer, NeuralNetwork network,
                           boolean enabled, double learningRate) {
        this(vectorizer, network, enabled, learningRate, Path.of("mood_feedback.csv"));
    }

    public FeedbackTrainer(TfidfVectorizer vectorizer, NeuralNetwork network,
                           boolean enabled, double learningRate, Path feedbackPath) {
        this.vectorizer = vectorizer;
        this.network = network;
        this.enabled = enabled;
        this.learningRate = learningRate;
        this.feedbackPath = feedbackPath;
    }

    public void apply(String text, String label, Map<String, Integer> labelToIndex) throws IOException {
        if (!enabled) {
            return;
        }

        if (labelToIndex.containsKey(label)) {
            double[] x = vectorizer.transform(text);
            int y = labelToIndex.get(label);
            for (int i = 0; i < STEPS; i++) {
                network.trainOne(x, y, learningRate);
            }
        }

        save(text, label);
    }

    private void save(String text, String label) throws IOException {
        String escaped = text.replace("\\", "\\\\").replace("\"", "\\\"");
        try (BufferedWriter w = Files.newBufferedWriter(
                feedbackPath, StandardCharsets.UTF_8,
                StandardOpenOption.CREATE, StandardOpenOption.APPEND)) {
            w.write('"' + escaped + "\"," + label);
            w.newLine();
        }
    }
}
