package use_case.load_corpus;

import java.nio.file.Path;
import java.util.List;

import static java.util.List.copyOf;

/**
 * Holds the paths of the files selected by the users.
 */
public class LoadCorpusInputData {
    private final List<Path> paths;
    private final boolean removal;
    private final int sourceIndex;

    public LoadCorpusInputData(List<Path> paths) {
        this.paths = copyOf(paths);
        this.removal = false;
        this.sourceIndex = -1;
    }

    public LoadCorpusInputData(int sourceIndex){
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
