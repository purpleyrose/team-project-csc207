package use_case.load_corpus;

import java.nio.file.Path;
import java.util.List;

import static java.util.List.copyOf;

/**
 * Holds the paths of the files selected by the users.
 */
public class LoadCorpusInputData {
    private final List<Path> paths;

    public LoadCorpusInputData(List<Path> paths) {
        this.paths = copyOf(paths);
    }

    public List<Path> getPaths() {
        return paths;
    }
}
