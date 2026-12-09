package app;

import interface_adapter.gutenberg_import.ImportController;
import interface_adapter.gutenberg_import.ImportPresenter;
import interface_adapter.gutenberg_import.ImportViewModel;
import interface_adapter.gutenberg_search.SearchController;
import interface_adapter.gutenberg_search.SearchPresenter;
import interface_adapter.gutenberg_search.SearchViewModel;
import java.util.Objects;
import use_case.gutenberg_import.DownloadDataAccessInterface;
import use_case.gutenberg_import.ImportCorpusDataAccessInterface;
import use_case.gutenberg_import.ImportInteractor;
import use_case.gutenberg_search.SearchDataAccessInterface;
import use_case.gutenberg_search.SearchInteractor;
import view.GutenbergImportPanel;

/**
 * Creates the Gutenberg adapters and panel without coupling the Swing view to data access.
 * AppBuilder supplies the one shared corpus store used by the other application use cases.
 */
public final class GutenbergPanelFactory {
    private GutenbergPanelFactory() {
    }

    /** Includes the import view model so AppBuilder can refresh the shared corpus display. */
    public record Components(GutenbergImportPanel panel, ImportViewModel importViewModel) {
        /**
         * Validates the components.
         *
         * @throws NullPointerException if {@code panel} or {@code importViewModel} is null
         */
        public Components {
            Objects.requireNonNull(panel, "panel");
            Objects.requireNonNull(importViewModel, "importViewModel");
        }
    }

    /**
     * Wires the Gutenberg search and import use cases and builds their panel.
     *
     * @param searchDao the data access object used to search Project Gutenberg
     * @param downloadDao the data access object used to download book text
     * @param sharedCorpusStore the corpus store that imported books are added to
     * @return the panel together with its import view model
     * @throws NullPointerException if any argument is null
     */
    public static Components create(SearchDataAccessInterface searchDao,
                                    DownloadDataAccessInterface downloadDao,
                                    ImportCorpusDataAccessInterface sharedCorpusStore) {
        Objects.requireNonNull(searchDao, "searchDao");
        Objects.requireNonNull(downloadDao, "downloadDao");
        Objects.requireNonNull(sharedCorpusStore, "sharedCorpusStore");

        SearchViewModel searchViewModel = new SearchViewModel();
        SearchPresenter searchPresenter = new SearchPresenter(searchViewModel);
        SearchInteractor searchInteractor = new SearchInteractor(searchDao, searchPresenter);
        SearchController searchController = new SearchController(searchInteractor, searchViewModel);

        ImportViewModel importViewModel = new ImportViewModel();
        ImportPresenter importPresenter = new ImportPresenter(importViewModel);
        ImportInteractor importInteractor = new ImportInteractor(
                downloadDao, sharedCorpusStore, importPresenter);
        ImportController importController = new ImportController(importInteractor, importViewModel);

        GutenbergImportPanel panel = new GutenbergImportPanel(
                searchController, searchViewModel, importController, importViewModel);
        return new Components(panel, importViewModel);
    }
}
