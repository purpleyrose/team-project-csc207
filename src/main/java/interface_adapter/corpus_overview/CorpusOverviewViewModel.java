package interface_adapter.corpus_overview;

import java.beans.PropertyChangeListener;
import java.beans.PropertyChangeSupport;
import java.util.List;
import java.util.Objects;

/** Observable snapshot of the complete corpus, regardless of source provider. */
public final class CorpusOverviewViewModel {
    /** Local index is used only by the local-file removal use case; -1 means not local. */
    public record SourceView(String title, String sourceType, String preview,
                             int localIndex) {
        public SourceView {
            Objects.requireNonNull(title, "title");
            Objects.requireNonNull(sourceType, "sourceType");
            Objects.requireNonNull(preview, "preview");
        }
        public boolean isLocalFile() {
            return localIndex >= 0;
        }
    }

    public record OverviewState(List<SourceView> sources, int textLength,
                                long uniqueCharacters, boolean readyForTraining,
                                String preview) {
        public OverviewState {
            sources = List.copyOf(Objects.requireNonNull(sources, "sources"));
            Objects.requireNonNull(preview, "preview");
        }
    }

    private final PropertyChangeSupport changes = new PropertyChangeSupport(this);
    private OverviewState state = new OverviewState(List.of(), 0, 0, false, "");

    public OverviewState getState() {
        return state;
    }

    public void show(OverviewState next) {
        OverviewState previous = state;
        state = Objects.requireNonNull(next, "next");
        changes.firePropertyChange("state", previous, next);
    }

    public void addPropertyChangeListener(PropertyChangeListener listener) {
        changes.addPropertyChangeListener(listener);
    }

    public void removePropertyChangeListener(PropertyChangeListener listener) {
        changes.removePropertyChangeListener(listener);
    }
}
