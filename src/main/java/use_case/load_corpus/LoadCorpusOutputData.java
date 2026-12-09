package use_case.load_corpus;

import java.nio.file.Path;
import java.util.ArrayList;
import java.util.List;

/**
 * Holds the summary of a successfully loaded corpus.
 */
public class LoadCorpusOutputData {
    private final List<String> sourceNames;
    private final String preview;
    private final long uniqueCharacters;
    private List<Source> activeSources = List.of();
    private List<Source> uploadHistory = List.of();
    private boolean readyToTrain;
    private int fileCount;
    private int textLength;

    /**
     * Creates a corpus summary.
     *
     * @param fileCount the number of loaded files
     * @param textLength the length of the full corpus text
     * @param sourceNames the names of the loaded sources (copied)
     * @param preview a preview of the corpus text
     * @param uniqueCharacters the number of distinct characters in the corpus
     */
    public LoadCorpusOutputData(int fileCount, int textLength, List<String> sourceNames,
                                String preview, long uniqueCharacters) {
        this.fileCount = fileCount;
        this.textLength = textLength;
        this.sourceNames = List.copyOf(sourceNames);
        this.preview = preview;
        this.uniqueCharacters = uniqueCharacters;
    }

    /**
     * Creates the data displayed after a successful Load or removal.
     */
    public LoadCorpusOutputData(List<Source> activeSources, List<Source> uploadHistory,
                                int textLength, String preview, long uniqueCharacters,
                                boolean readyToTrain) {
        this(activeSources.size(), textLength, namesOf(activeSources), preview, uniqueCharacters);
        this.activeSources = List.copyOf(activeSources);
        this.uploadHistory = List.copyOf(uploadHistory);
        this.readyToTrain = readyToTrain;
    }

    public int getFileCount() {

        return fileCount;
    }

    public int getTextLength() {

        return textLength;
    }

    public List<String> getSourceNames() {
        return sourceNames;
    }

    public String getPreview() {
        return preview;
    }

    public long getUniqueCharacters() {
        return uniqueCharacters;
    }

    private static List<String> namesOf(List<Source> sources) {
        List<String> names = new ArrayList<>();
        for (Source source : sources) {
            names.add(source.getName());
        }
        return names;
    }

    public List<Source> getActiveSources() {
        return activeSources;
    }

    public List<Source> getUploadHistory() {
        return uploadHistory;
    }

    public boolean isReadyToTrain() {
        return readyToTrain;
    }

    /** A loaded local file: its absolute path, display name and text. */
    public static final class Source {
        private final Path path;
        private final String name;
        private final String text;

        /**
         * Creates a loaded source.
         *
         * @param path the normalized absolute path of the file
         * @param name the file name shown to the user
         * @param text the file's contents
         */
        public Source(Path path, String name, String text) {
            this.path = path;
            this.name = name;
            this.text = text;
        }

        public Path getPath() {
            return path;
        }

        public String getName() {
            return name;
        }

        public String getText() {
            return text;
        }
    }
}
