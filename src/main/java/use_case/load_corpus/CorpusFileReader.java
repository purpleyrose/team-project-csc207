package use_case.load_corpus;

import java.io.IOException;
import java.nio.file.Path;

/**
 * Read the texts from the selected files.
 */
public interface CorpusFileReader {

    /**
     * Returns the contents of the selected files.
     *
     * @param path the file to read
     * @return the file's text
     * @throws IOException if the file cannot be read
     */
    String readFile(Path path) throws IOException;
}
