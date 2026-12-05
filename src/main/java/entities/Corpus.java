package entities;

import java.util.List;

import java.util.ArrayList;

public class Corpus {
    private final List<CorpusSource> sources;
    private final int minimumLength;

    public Corpus(List<CorpusSource> sources){
        this(sources, 1);
    }

    public Corpus(List<CorpusSource> sources, int minimumLength){
        this.sources = List.copyOf(sources);
        this.minimumLength = minimumLength;
    }

    public List<CorpusSource> getSources(){
        return sources;
    }

    public String getFullText(){
        String fullText = "";
        boolean firstFile = true;

        for (CorpusSource source : sources){
            if(!firstFile){
                fullText += "\n";
            }
            fullText += source.getText();
            firstFile = false;
        }
        return fullText;
    }

    public int size(){
        return getFullText().length();
    }

    public boolean isLargeEnoughToTrain(){
        String fullText = getFullText();
        return !fullText.isBlank() && fullText.length() >= minimumLength;
    }


    /**
     * Returns a new corpus containing all existing sources
     * plus the specified source.
     *
     * Preserves the current minimum training length.
     *
     * @param source the source to add
     * @return a new corpus with the additional source
     */
    public Corpus withAddedSource(CorpusSource source) {
        List<CorpusSource> updatedSources =
                new ArrayList<>(sources);

        updatedSources.add(source);

        return new Corpus(updatedSources, minimumLength);
    }
}
