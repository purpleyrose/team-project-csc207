package use_case.load_corpus;

import static java.util.List.copyOf;

import java.nio.file.Path;
import java.util.List;

/**
 * Holds the paths of the files selected by the users.
 */
public class LoadCorpusInputData {
    private final List<Path> paths;
    private final boolean removal;
    private final int sourceIndex;

    /**
     * Creates a request to load the given files.
     *
     * @param paths the paths of the selected files (copied)
     */
    public LoadCorpusInputData(List<Path> paths) {
        this.paths = copyOf(paths);
        this.removal = false;
        this.sourceIndex = -1;
    }

    /**
     * Creates a request to remove a source from the active corpus.
     *
     * @param sourceIndex the zero-based position of the source to remove
     */
    public LoadCorpusInputData(int sourceIndex) {
        this.paths = List.of();
        this.removal = true;
        this.sourceIndex = sourceIndex;
    }

    public boolean isRemoval() {
        return removal;
    }

    public int getSourceIndex() {
        return sourceIndex;
    }

    public List<Path> getPaths() {
        return paths;
    }
}
