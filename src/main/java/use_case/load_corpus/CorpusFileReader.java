package use_case.load_corpus;

import java.io.IOException;
import java.nio.file.Path;

/**
 * Read the texts from the selected files
 */
public interface CorpusFileReader {

    /**
     * Returns the contents of the selected files
     */
    String readFile(Path path) throws IOException;
}
