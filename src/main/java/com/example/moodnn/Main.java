package com.example.moodnn;

import java.io.PrintStream;
import java.nio.charset.StandardCharsets;
import java.nio.file.Path;

public class Main {

    public static void main(String[] args) throws Exception {
        System.setOut(new PrintStream(System.out, true, StandardCharsets.UTF_8));
        boolean trainOnTheFly = args.length > 0 && (args[0].equals("-t") || args[0].equals("--train"));
        Interpreter interpreter = new Interpreter(0.03,
                5000, 128, 64, 30, 42L);
        interpreter.train(Path.of("mood_train.csv"));
        interpreter.start(trainOnTheFly);
    }
}
