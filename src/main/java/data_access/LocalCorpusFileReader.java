package data_access;

import use_case.load_corpus.CorpusFileReader;

import java.io.IOException;
import java.nio.file.Files;
import java.nio.file.Path;
import java.util.ArrayList;
import java.util.List;

/**
 * Read local text files for the Local Corpus use case.
 */
public class LocalCorpusFileReader implements CorpusFileReader {

    @Override
    public String readFile(Path path) throws IOException {
        return Files.readString(path);
    }

    /**
     * Read the files in given order and insert a new line between their contents.
     *
     * @param paths the paths of the selected files
     * @return the combined text
     * @throws IOException if any selected file cannot be read
     */
    public String readFiles(List<Path> paths) throws IOException{
        List<String> fileTexts = new ArrayList<>();

        for(Path path : paths){
            String text = Files.readString(path);
            fileTexts.add(text);
        }

        return String.join("\n", fileTexts);
    }
}
