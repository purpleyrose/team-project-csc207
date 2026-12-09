package use_case.gutenberg_search;

/** User-provided search terms and optional author lifespan filters. */
public class SearchInputData {
    private final String query;
    private final Integer authorYearStart;
    private final Integer authorYearEnd;
    private final boolean bySubject;

    /**
     * Creates search input data.
     *
     * @param query the search terms
     * @param authorYearStart optional earliest author year, or null
     * @param authorYearEnd optional latest author year, or null
     * @param bySubject whether to search by subject rather than by general terms
     */
    public SearchInputData(String query, Integer authorYearStart,
                           Integer authorYearEnd, boolean bySubject) {
        this.query = query;
        this.authorYearStart = authorYearStart;
        this.authorYearEnd = authorYearEnd;
        this.bySubject = bySubject;
    }

    public String getQuery() {
        return query;
    }

    public Integer getAuthorYearStart() {
        return authorYearStart;
    }

    public Integer getAuthorYearEnd() {
        return authorYearEnd;
    }

    public boolean isBySubject() {
        return bySubject;
    }
}
