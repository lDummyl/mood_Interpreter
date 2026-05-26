package com.example.moodnn;

import java.io.PrintStream;
import java.nio.charset.StandardCharsets;
import java.nio.file.Files;
import java.nio.file.Path;

public class Main {

    public static void main(String[] args) throws Exception {
        System.setOut(new PrintStream(System.out, true, StandardCharsets.UTF_8));

        boolean trainOnTheFly = hasFlag(args, "-t", "--train");
        boolean saveWeights = hasFlag(args, "-s", "--save");
        boolean loadWeights = hasFlag(args, "-l", "--load");

        Interpreter interpreter = new Interpreter(0.03, 8000, 256, 128, 20, 42L);

        Path weightsPath = Path.of("mood_weights.bin");
        interpreter.loadData(Path.of("mood_train.csv"));

        if (loadWeights && Files.exists(weightsPath)) {
            interpreter.loadWeights(weightsPath);
        } else {
            interpreter.trainNetwork();
            if (saveWeights) {
                interpreter.saveWeights(weightsPath);
            }
        }

        interpreter.start(trainOnTheFly);
    }

    private static boolean hasFlag(String[] args, String shortFlag, String longFlag) {
        for (String a : args) {
            if (a.equals(shortFlag) || a.equals(longFlag)) return true;
        }
        return false;
    }
}
