package com.example.moodnn;

import java.util.*;
import java.util.regex.Pattern;

public class Tokenizer {
    private static final Pattern NON_LETTER = Pattern.compile("[^\\p{L}\\p{Nd}\\s]+");

    private final Set<String> noiseWords = Set.of(
            "и","в","во","на","с","со","а","но","что","как","у","по","из","за","к","ко",
            "не","ни","я","мы","ты","вы","он","она","оно","они","это","тот","та","те",
            "бы","ли","же","о","об","от","до","для","под","над","при","про","ну"
    );

    public List<String> tokenize(String text) {
        String cleaned = NON_LETTER.matcher(text.toLowerCase(Locale.ROOT)).replaceAll(" ");
        String[] raw = cleaned.trim().split("\\s+");
        List<String> tokens = new ArrayList<>();

        for (String token : raw) {
            if (token.isBlank()) continue;
            if (token.length() < 2) continue;
            if (noiseWords.contains(token)) continue;
            tokens.add(token);
        }

        return tokens;
    }
}
