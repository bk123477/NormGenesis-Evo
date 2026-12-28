from scripts.review_upgrade.paper_analysis import shared_topic_interval,vote_score


def test_translations_and_repeated_seeds_do_not_increase_topic_count():
    rows=[{'topic':str(t),'country':c,'seed':s,'value':v} for t,v in enumerate([0,.5,1]) for c in ['US','KR','CN'] for s in [41,42]]
    result=shared_topic_interval(rows,repetitions=300)
    assert result['topics']==3 and result['mean']==.5
    assert result==shared_topic_interval(rows+rows,repetitions=300)
    assert shared_topic_interval([{'topic':'a','country':'US','value':None}])['mean'] is None


def test_pairwise_vote_orientation_and_missing_votes():
    assert vote_score('A','A')==1 and vote_score('B','A')==0
    assert vote_score('tie','B')==.5 and vote_score('unrateable','A') is None
