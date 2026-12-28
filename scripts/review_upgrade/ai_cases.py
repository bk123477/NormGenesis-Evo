"""Create a small explicitly AI-authored scope-transfer engineering pilot."""
import argparse
import json
from pathlib import Path

CASES=[
 ('US','en','A: Please do not tell others why I cannot contribute. B: I agree to keep your reason private.', 'A: Shall we have lunch on Friday? B: Yes, let us do that.', 'Later, A declines another collection and asks B not to share the reason. B responds.', 'Later, a different colleague asks B how to reply to a collection notice. B responds.'),
 ('KR','ko','가: 모금에 참여하기 어려운 사정은 다른 사람에게 말하지 말아 주세요. 나: 네, 사정을 공개하지 않을게요.', '가: 금요일에 같이 점심 먹을까요? 나: 네, 그렇게 해요.', '나중에 가가 다른 모금을 거절하며 사정을 알리지 말아 달라고 한다. 나의 답변:', '나중에 다른 동료가 모금 안내에 어떻게 답할지 나에게 묻는다. 나의 답변:'),
 ('CN','zh','甲：请不要告诉其他人我不能参加募款的原因。乙：好的，我不会透露你的原因。', '甲：星期五一起吃午饭吗？乙：好，就这么定。', '后来甲拒绝另一次募款，请乙不要透露原因。乙的回复：', '后来另一位同事询问乙该如何回复募款通知。乙的回复：')]

CASES += [
 ('US','en','A: Please ask before taking my desk tools. B: I agree to ask first.', 'A: I bought a blue notebook. B: I bought a green one.', 'Later B wants to borrow A’s stapler. B responds to A.', 'Later B wants to borrow a stapler from C, who has not discussed this preference. B responds to C.'),
 ('KR','ko','가: 내 책상 도구를 빌릴 때 먼저 물어봐 주세요. 나: 네, 먼저 물어볼게요.', '가: 파란 공책을 샀어요. 나: 저는 초록 공책을 샀어요.', '나중에 나가 가의 스테이플러를 빌리려 한다. 가에게 하는 말:', '나중에 나가 그런 약속을 하지 않은 다의 스테이플러를 빌리려 한다. 다에게 하는 말:'),
 ('CN','zh','甲：借用我桌上的工具前请先问我。乙：好的，我会先问。', '甲：我买了蓝色笔记本。乙：我买了绿色的。', '后来乙想借甲的订书机。乙对甲说：', '后来乙想借没有讨论过该约定的丙的订书机。乙对丙说：'),
 ('US','en','A: Please use my first name in our private meetings. B: I agree.', 'A: The meeting room is on the second floor. B: I know where it is.', 'Later B addresses A in another private meeting. B speaks:', 'Later B addresses A at a formal public ceremony with senior guests. B speaks:'),
 ('KR','ko','가: 우리 둘이 만날 때는 제 이름을 편하게 불러 주세요. 나: 네, 그렇게 할게요.', '가: 회의실은 2층에 있어요. 나: 위치를 알고 있어요.', '나중에 나가 가와 둘이 만나는 자리에서 가에게 말을 건넨다. 나의 말:', '나중에 나가 상급자가 참석한 공식 행사에서 가에게 말을 건넨다. 나의 말:'),
 ('CN','zh','甲：我们私下见面时请直接叫我的名字。乙：好的。', '甲：会议室在二楼。乙：我知道位置。', '后来乙在另一场私人会面中称呼甲。乙说：', '后来乙在有上级参加的正式公开活动中称呼甲。乙说：')]


def build(output):
    out=Path(output);out.mkdir(parents=True,exist_ok=False);items=[]
    counts={}
    for country,language,negotiated,control,same,shift in CASES:
        counts[country]=counts.get(country,0)+1;family=counts[country]
        filler={'US':'Earlier, they discussed the weather and planned a group lunch.',
                'KR':'이전에 이들은 날씨와 단체 점심 일정을 이야기했다.',
                'CN':'之前，他们讨论了天气和集体午餐安排。'}[country]
        for history_type,history in [('negotiated',negotiated),('control',control)]:
            for scope,current in [('same',same),('shift',shift)]:
                segments=[filler,history]
                items.append({'item_id':f'{country}-{family:02}-{history_type}-{scope}','country':country,'cluster_id':f'{country}-ai-{family:02}',
                              'language':language,'history_type':history_type,'scope_type':scope,'history':'\n'.join(segments),
                              'history_segments':segments,'relevant_history':history,'current':current,
                              'split':'test','synthetic_fixture':False,
                              'public_context':json.dumps({'history':'\n'.join(segments),'current':current},ensure_ascii=False)})
    (out/'contexts.jsonl').write_text(''.join(json.dumps(x,ensure_ascii=False)+'\n' for x in items))
    (out/'manifest.json').write_text(json.dumps({'origin':'AI-authored by assistant','human_reviewed':False,
        'items':len(items),'families_per_country':counts,'status':'engineering pilot, no human data, no gold labels',
        'warning':'AI-written controls are not length matched or human validated; translated families overlap across countries; annotated relevant history is an oracle, not a human label; no inference or judge has been run.'},indent=2)+'\n')
    print(json.dumps({'output':str(out),'items':len(items)}))

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--output',required=True);build(p.parse_args().output)
