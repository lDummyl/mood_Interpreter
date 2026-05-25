package com.example.moodnn;

import java.io.PrintStream;
import java.nio.charset.StandardCharsets;
import java.nio.file.Path;
import java.util.*;

public class Main {

    public static void main(String[] args) throws Exception {
        System.setOut(new PrintStream(System.out, true, StandardCharsets.UTF_8));
        Path csvPath = Path.of("mood_train.csv");

        CsvDatasetLoader loader = new CsvDatasetLoader();
        List<TrainingSample> samples = loader.load(csvPath);

        if (samples.isEmpty()) {
            throw new IllegalStateException("Dataset is empty");
        }

        Tokenizer tokenizer = new Tokenizer();
        TfidfVectorizer vectorizer = new TfidfVectorizer(tokenizer, 5000);
        vectorizer.fit(samples.stream().map(TrainingSample::text).toList());

        Map<String, Integer> labelToIndex = new LinkedHashMap<>();
        List<String> indexToLabel = new ArrayList<>();
        for (TrainingSample s : samples) {
            if (!labelToIndex.containsKey(s.label())) {
                labelToIndex.put(s.label(), labelToIndex.size());
                indexToLabel.add(s.label());
            }
        }

        NeuralNetwork net = new NeuralNetwork(
                vectorizer.size(),
                128,
                64,
                indexToLabel.size(),
                42L
        );

        int epochs = 30;
        double learningRate = 0.03;
        Random rnd = new Random(42);

        List<TrainingSample> train = new ArrayList<>(samples);

        for (int epoch = 1; epoch <= epochs; epoch++) {
            Collections.shuffle(train, rnd);

            double totalLoss = 0.0;
            int correct = 0;

            for (TrainingSample sample : train) {
                double[] x = vectorizer.transform(sample.text());
                int y = labelToIndex.get(sample.label());

                double loss = net.trainOne(x, y, learningRate);
                totalLoss += loss;

                int pred = net.predictClass(x);
                if (pred == y) {
                    correct++;
                }
            }

            double avgLoss = totalLoss / train.size();
            double acc = (double) correct / train.size();

            System.out.printf(Locale.US,
                    "epoch=%d loss=%.4f acc=%.4f%n",
                    epoch, avgLoss, acc);
        }

        ModelBundle model = new ModelBundle(vectorizer, net, labelToIndex, indexToLabel);

        System.out.println();
        System.out.println("Доступные настроения: " + String.join(", ", indexToLabel));
        System.out.println("Введите текст для анализа (или 'exit' для выхода):");
        System.out.println();

        try (Scanner scanner = new Scanner(System.in, "UTF-8")) {
            while (true) {
                System.out.print("> ");
                String input = scanner.nextLine().trim();
                if (input.isBlank()) continue;
                if (input.equalsIgnoreCase("exit")) break;

                ModelBundle.Prediction prediction = model.predict(input);

                System.out.println("  Настроение: " + prediction.label());
                System.out.printf(Locale.US, "  Уверенность: %.2f%%%n", prediction.confidence() * 100);

                System.out.print("  Вероятности: ");
                double[] probs = prediction.probabilities();
                for (int i = 0; i < probs.length; i++) {
                    System.out.printf(Locale.US, "%s=%.1f%%  ", indexToLabel.get(i), probs[i] * 100);
                }
                System.out.println();
                System.out.println();
            }
        }
    }
}
