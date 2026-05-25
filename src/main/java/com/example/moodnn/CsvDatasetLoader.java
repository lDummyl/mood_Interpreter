package com.example.moodnn;

import java.io.BufferedReader;
import java.io.IOException;
import java.nio.charset.StandardCharsets;
import java.nio.file.Files;
import java.nio.file.Path;
import java.util.ArrayList;
import java.util.List;

public class CsvDatasetLoader {

    public List<TrainingSample> load(Path path) throws IOException {
        List<TrainingSample> samples = new ArrayList<>();

        try (BufferedReader br = Files.newBufferedReader(path, StandardCharsets.UTF_8)) {
            String line;
            boolean first = true;

            while ((line = br.readLine()) != null) {
                if (line.isBlank()) continue;
                if (first) {
                    first = false;
                    if (line.toLowerCase().startsWith("text,label")) {
                        continue;
                    }
                }

                String[] parts = splitLastComma(line);
                if (parts == null) continue;

                String text = unquote(parts[0].trim());
                String label = unquote(parts[1].trim());

                if (!text.isBlank() && !label.isBlank()) {
                    samples.add(new TrainingSample(text, label));
                }
            }
        }

        return samples;
    }

    private String[] splitLastComma(String line) {
        int idx = line.lastIndexOf(',');
        if (idx < 0) return null;
        String left = line.substring(0, idx);
        String right = line.substring(idx + 1);
        return new String[]{left, right};
    }

    private String unquote(String s) {
        if (s.length() >= 2 && s.startsWith("\"") && s.endsWith("\"")) {
            return s.substring(1, s.length() - 1).replace("\"\"", "\"");
        }
        return s;
    }
}
