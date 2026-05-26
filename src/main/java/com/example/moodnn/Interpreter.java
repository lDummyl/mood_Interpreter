package com.example.moodnn;

import java.io.IOException;
import java.nio.file.Files;
import java.nio.file.Path;
import java.util.*;

public class Interpreter {

    private final double learningRate;
    private final int vocabSize;
    private final int hidden1Size;
    private final int hidden2Size;
    private final int epochs;
    private final long seed;
    private final Random random;
    private TfidfVectorizer vectorizer;
    private NeuralNetwork network;
    private ModelBundle model;
    private Map<String, Integer> labelToIndex;
    private List<String> indexToLabel;
    private FeedbackTrainer feedback;

    public Interpreter(double learningRate, int vocabSize,
                       int hidden1Size, int hidden2Size,
                       int epochs, long seed) {
        this.learningRate = learningRate;
        this.vocabSize = vocabSize;
        this.hidden1Size = hidden1Size;
        this.hidden2Size = hidden2Size;
        this.epochs = epochs;
        this.seed = seed;
        this.random = new Random(seed);
    }

    public void loadData(Path dataPath) throws IOException {
        List<TrainingSample> samples = loadSamples(dataPath);
        buildVectorizer(samples);
        buildLabels(samples);
    }

    public void trainNetwork() throws IOException {
        if (vectorizer == null || labelToIndex == null) {
            throw new IllegalStateException("Сначала загрузите данные через loadData()");
        }
        createNetwork();
        runTraining(loadSamples(Path.of("mood_train.csv")));
        this.model = new ModelBundle(vectorizer, network, labelToIndex, indexToLabel);
    }

    public void loadWeights(Path weightsPath) throws IOException {
        this.network = NeuralNetwork.load(weightsPath);
        this.model = new ModelBundle(vectorizer, network, labelToIndex, indexToLabel);
        System.out.println("Веса загружены из " + weightsPath);
    }

    public void saveWeights(Path weightsPath) throws IOException {
        network.save(weightsPath);
        System.out.println("Веса сохранены в " + weightsPath);
    }

    private List<TrainingSample> loadSamples(Path dataPath) throws IOException {
        CsvDatasetLoader loader = new CsvDatasetLoader();
        List<TrainingSample> samples = new ArrayList<>(loader.load(dataPath));
        if (samples.isEmpty()) {
            throw new IllegalStateException("Dataset is empty");
        }
        Path feedbackPath = Path.of("mood_feedback.csv");
        if (Files.exists(feedbackPath)) {
            samples.addAll(loader.load(feedbackPath));
        }
        return samples;
    }

    private void buildVectorizer(List<TrainingSample> samples) {
        this.vectorizer = new TfidfVectorizer(vocabSize);
        vectorizer.fit(samples.stream().map(TrainingSample::text).toList());
    }

    private void buildLabels(List<TrainingSample> samples) {
        this.labelToIndex = new LinkedHashMap<>();
        this.indexToLabel = new ArrayList<>();
        for (TrainingSample s : samples) {
            if (!labelToIndex.containsKey(s.label())) {
                labelToIndex.put(s.label(), labelToIndex.size());
                indexToLabel.add(s.label());
            }
        }
    }

    private void createNetwork() {
        this.network = new NeuralNetwork(vectorizer.size(), hidden1Size, hidden2Size,
                indexToLabel.size(), seed);
    }

    private void runTraining(List<TrainingSample> samples) {
        List<TrainingSample> shuffled = new ArrayList<>(samples);

        for (int epoch = 1; epoch <= epochs; epoch++) {
            Collections.shuffle(shuffled, random);

            double totalLoss = 0.0;
            int correct = 0;

            for (TrainingSample sample : shuffled) {
                double[] x = vectorizer.transform(sample.text());
                int y = labelToIndex.get(sample.label());

                double loss = network.trainOne(x, y, learningRate);
                totalLoss += loss;

                int pred = network.predictClass(x);
                if (pred == y) correct++;
            }

            double avgLoss = totalLoss / shuffled.size();
            double acc = (double) correct / shuffled.size();

            System.out.printf(Locale.US,
                    "epoch=%d loss=%.4f acc=%.4f%n",
                    epoch, avgLoss, acc);
        }
    }

    public void start(boolean trainOnTheFly) throws IOException {
        this.feedback = new FeedbackTrainer(vectorizer, network, trainOnTheFly, learningRate);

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

                System.out.print("  Согласны? [д/н/пропустить]: ");
                String answer = scanner.nextLine().trim().toLowerCase();

                String finalLabel = resolveLabel(answer, prediction.label(), scanner);
                if (finalLabel == null) {
                    System.out.println();
                    continue;
                }

                feedback.apply(input, finalLabel, labelToIndex);
                System.out.println();
            }
        }
    }

    private String resolveLabel(String answer, String predicted, Scanner scanner) {
        if (answer.isBlank() || answer.startsWith("п") || answer.startsWith("s")) {
            return null;
        }
        if (answer.startsWith("д") || answer.startsWith("y")) {
            System.out.println("  Записано как: " + predicted);
            return predicted;
        }
        return pickLabel(scanner, predicted);
    }

    private String pickLabel(Scanner scanner, String fallback) {
        printOptions();
        String choice = scanner.nextLine().trim();
        int num = toInt(choice);

        if (num >= 1 && num <= indexToLabel.size()) {
            return indexToLabel.get(num - 1);
        }
        return readCustomLabel(scanner, fallback);
    }

    private void printOptions() {
        System.out.println("  Варианты:");
        for (int i = 0; i < indexToLabel.size(); i++) {
            System.out.printf("    %d: %s%n", i + 1, indexToLabel.get(i));
        }
        System.out.println("    0: свой вариант");
        System.out.print("  Выберите номер или введите своё: ");
    }

    private String readCustomLabel(Scanner scanner, String fallback) {
        System.out.print("  Введите своё настроение: ");
        String custom = scanner.nextLine().trim().toLowerCase();
        if (custom.isBlank()) {
            return fallback;
        }
        if (!labelToIndex.containsKey(custom)) {
            System.out.println("  Добавлено новое настроение: " + custom
                    + " (будет учтено при перезапуске)");
        }
        return custom;
    }

    private static int toInt(String s) {
        try {
            return Integer.parseInt(s);
        } catch (NumberFormatException e) {
            return -1;
        }
    }
}
