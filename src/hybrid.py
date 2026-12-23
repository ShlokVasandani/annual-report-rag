def rrf(rankings: list[list], k: int = 60) -> list:
    scores = {}
    for ranking in rankings:
        for rank, item in enumerate(ranking, start=1):
            scores[item] = scores.get(item,0)+(1/(k+rank))
    return sorted(scores, key=scores.get, reverse=True) 