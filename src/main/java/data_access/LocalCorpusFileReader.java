package data_access;

import use_case.load_corpus.CorpusFileReader;

import java.io.IOException;
import java.nio.file.Files;
import java.nio.file.Path;
import java.util.ArrayList;
import java.util.List;

/**
 * Reads local files for the Load Corpus use case.
 */
public class LocalCorpusFileReader implements CorpusFileReader {
    @Override
    public String readFile(Path path) throws IOException {
        return Files.readString(path);
    }

    /**
     * Reads the selected files in order with a newline between their contents.
     *
     * @param paths the paths of the selected files
     * @return the combined text
     * @throws IOException if any selected file cannot be read
     */
    public String readFiles(List<Path> paths) throws IOException {
        List<String> fileTexts = new ArrayList<>();

        for (Path path : paths) {
            fileTexts.add(readFile(path));
        }

        return String.join("\n", fileTexts);
    }
}
