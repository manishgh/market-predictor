"""Compiled multi-label news catalyst and binary FDA/clinical event regex rules."""

from __future__ import annotations

import re
from typing import Final

RETROSPECTIVE_NOISE_RE: Final[re.Pattern[str]] = re.compile(
    r"\b(?:why\s+.{0,60}\bshares\b|biggest\s+(?:stock\s+)?movers|stocks?\s+to\s+watch|"
    r"trending\s+stocks|market\s+roundup|most\s+active\s+stocks|market\s+clubhouse)\b",
    re.IGNORECASE,
)

_GUIDANCE_MODIFIERS: Final[str] = (
    r"(?:its\s+|full[\s-]year\s+|fy\s*\d{2,4}\s+|q[1-4]\s+|annual\s+|quarterly\s+|"
    r"20\d{2}\s+|revenue\s+|eps\s+|earnings\s+|profit\s+|ebitda\s+|sales\s+|margin\s+|"
    r"operating\s+|financial\s+|adjusted\s+){0,5}"
)

GUIDANCE_RAISE_RE: Final[re.Pattern[str]] = re.compile(
    rf"(?:"
    rf"\b(?:raises?|raised|hikes?|hiked|boosts?|boosted|lifts?|lifted|increases?|increased|"
    rf"revises?\s+up(?:ward)?|ups?|upped)\s+{_GUIDANCE_MODIFIERS}(?:guidance|outlook|forecast|projections?)\b"
    rf"|\b(?:guidance|outlook|forecast)\s+(?:raised|lifted|increased|boosted|hiked|revised\s+up(?:ward)?|"
    rf"above\s+(?:consensus|estimates?|street|views?|expectations?))\b"
    rf"|\b(?:sees|guides?|projects?|forecasts?)\s+(?:fy\s*\d{{2,4}}|q[1-4]|full[\s-]year|annual|20\d{{2}})\s+"
    rf".{{0,45}}\babove\s+(?:consensus|estimates?|street|views?|expectations?)\b"
    rf"|\b(?:upbeat|stronger[\s-]than[\s-]expected)\s+(?:guidance|outlook|forecast)\b"
    rf")",
    re.IGNORECASE,
)

GUIDANCE_CUT_RE: Final[re.Pattern[str]] = re.compile(
    rf"(?:"
    rf"\b(?:cuts?|cut|lowers?|lowered|reduces?|reduced|slashes?|slashed|trims?|trimmed|"
    rf"withdraws?|withdrew|pulls?|pulled|suspends?|suspended|revises?\s+down(?:ward)?)\s+"
    rf"{_GUIDANCE_MODIFIERS}(?:guidance|outlook|forecast|projections?)\b"
    rf"|\b(?:guidance|outlook|forecast)\s+(?:cut|lowered|reduced|slashed|trimmed|withdrawn|"
    rf"pulled|suspended|revised\s+down(?:ward)?|below\s+(?:consensus|estimates?|street|views?|expectations?)|"
    rf"disappoints?|misses?)\b"
    rf"|\b(?:sees|guides?|projects?|forecasts?)\s+(?:fy\s*\d{{2,4}}|q[1-4]|full[\s-]year|annual|20\d{{2}})\s+"
    rf".{{0,45}}\bbelow\s+(?:consensus|estimates?|street|views?|expectations?)\b"
    rf"|\b(?:weak|soft|downbeat|lower[\s-]than[\s-]expected)\s+(?:guidance|outlook|forecast)\b"
    rf")",
    re.IGNORECASE,
)

_EARNINGS_MODIFIERS: Final[str] = (
    r"(?:q[1-4]\s+|fy\s*\d{2,4}\s+|quarterly\s+|annual\s+|wall\s+street\s+|analyst\s+|"
    r"consensus\s+|revenue\s+|sales\s+|eps\s+|earnings\s+|profit\s+|ebitda\s+|adjusted\s+){0,5}"
)

EARNINGS_BEAT_RE: Final[re.Pattern[str]] = re.compile(
    rf"(?:"
    rf"\b(?:beats?|beat|tops?|topped|exceeds?|exceeded|surpasses?|surpassed)\s+"
    rf"{_EARNINGS_MODIFIERS}(?:estimates?|expectations?|consensus|forecasts?|views?|eps|earnings|revenue|sales)\b"
    rf"|\b(?:eps|earnings|revenue|sales)\s+(?:beats?|beat|tops?|topped|exceeds?|exceeded)\b"
    rf"|\b(?:reports?|reported|posts?|posted)\s+(?:q[1-4]\s+|fy\s*\d{{2,4}}\s+|quarterly\s+)?(?:eps|earnings|revenue|sales)"
    rf"\s+above\s+(?:estimates?|consensus|expectations?|views?)\b"
    rf"|\b(?:stronger|better)[\s-]than[\s-]expected\s+(?:q[1-4]\s+|quarterly\s+|annual\s+)?"
    rf"(?:earnings|eps|results|revenue|sales|profit)\b"
    rf"|\b(?:earnings|eps|revenue|sales)\s+beat\b"
    rf"|\btop[\s-]and[\s-]bottom[\s-]line\s+beat\b"
    rf")",
    re.IGNORECASE,
)

EARNINGS_MISS_RE: Final[re.Pattern[str]] = re.compile(
    rf"(?:"
    rf"\b(?:misses?|missed|falls?\s+short\s+of|fell\s+short\s+of|lags?|lagged|trails?|trailed)\s+"
    rf"{_EARNINGS_MODIFIERS}(?:estimates?|expectations?|consensus|forecasts?|views?|eps|earnings|revenue|sales)\b"
    rf"|\b(?:eps|earnings|revenue|sales)\s+(?:misses?|missed|falls?\s+short)\b"
    rf"|\b(?:reports?|reported|posts?|posted)\s+(?:q[1-4]\s+|fy\s*\d{{2,4}}\s+|quarterly\s+)?(?:eps|earnings|revenue|sales)"
    rf"\s+below\s+(?:estimates?|consensus|expectations?|views?)\b"
    rf"|\b(?:weaker|worse|lower)[\s-]than[\s-]expected\s+(?:q[1-4]\s+|quarterly\s+|annual\s+)?"
    rf"(?:earnings|eps|results|revenue|sales|profit)\b"
    rf"|\b(?:earnings|eps|revenue|sales)\s+miss\b"
    rf"|\b(?:widens?\s+(?:quarterly\s+|net\s+)?loss|posts?\s+(?:wider|surprise)\s+loss)\b"
    rf")",
    re.IGNORECASE,
)

CONTRACT_WIN_RE: Final[re.Pattern[str]] = re.compile(
    r"(?:"
    r"\b(?:wins?|won|awarded|secures?|secured|signs?|signed|lands?|landed|inks?|inked|"
    r"receives?|received|selected\s+for)\s+"
    r"(?:a\s+|an\s+|new\s+|multi[\s-]year\s+|major\s+|long[\s-]term\s+|follow[\s-]on\s+|"
    r"\$[\d.,]+\s*(?:million|billion|m|b|k)?\s+|government\s+|dod\s+|defense\s+|federal\s+|"
    r"enterprise\s+|commercial\s+|supply\s+|procurement\s+){0,5}"
    r"(?:contracts?|deals?|agreements?|orders?|awards?|partnerships?)\b"
    r"|\b(?:contract|order|deal|award)\s+(?:win|wins|won|awarded|secured|signed|worth\s+\$)\b"
    r")",
    re.IGNORECASE,
)

CONTRACT_LOSS_RE: Final[re.Pattern[str]] = re.compile(
    r"(?:"
    r"\b(?:loses?|lost|terminates?|terminated|cancels?|canceled|cancelled|forfeits?|forfeited|"
    r"fails?\s+to\s+renew|non[\s-]renewal\s+of)\s+"
    r"(?!merger\s+agreement\b)"
    r"(?:a\s+|an\s+|its\s+|major\s+|key\s+|multi[\s-]year\s+|supply\s+|government\s+|"
    r"\$[\d.,]+\s*(?:million|billion|m|b|k)?\s+){0,4}"
    r"(?:contracts?|customers?|clients?|deals?|supply\s+agreements?|agreements?|orders?)\b"
    r"|\b(?:contract|order|deal|supply\s+agreement|customer)\s+"
    r"(?:loss|lost|terminated|termination|canceled|cancelled|cancellation|not\s+renewed|non[\s-]renewal|defection)\b"
    r")",
    re.IGNORECASE,
)

ACQUISITION_MA_RE: Final[re.Pattern[str]] = re.compile(
    r"\b(?:acquires?|acquired|acquisition\s+of|to\s+acquire|agrees?\s+to\s+(?:buy|acquire)|"
    r"buyout|merger\s+(?:with|agreement)|merges?\s+with|definitive\s+merger|takeover\s+(?:bid|offer)|"
    r"tender\s+offer|strategic\s+alternatives|spin[\s-]off|divests?|divestiture|"
    r"sells?\s+(?:its\s+)?(?:unit|division|subsidiary|business)|going[\s-]private|m&a)\b",
    re.IGNORECASE,
)

ACQUISITION_MA_NEG_RE: Final[re.Pattern[str]] = re.compile(
    r"\b(?:terminates?\s+merger|calls?\s+off\s+(?:merger|acquisition|deal)|"
    r"blocks?\s+(?:merger|acquisition)|abandons?\s+(?:bid|acquisition|merger)|"
    r"rejects?\s+(?:takeover|buyout)\s+(?:bid|offer))\b",
    re.IGNORECASE,
)

ANALYST_UPGRADE_RE: Final[re.Pattern[str]] = re.compile(
    r"(?:"
    r"\b(?:upgrades?|upgraded)\b.{0,55}\b(?:to\s+(?:buy|outperform|overweight|strong\s+buy|accumulate|add)|"
    r"rating|stock|shares)\b"
    r"|\b(?:raises?|raised|lifts?|lifted|hikes?|hiked|boosts?|boosted|increases?|increased)\b.{0,35}\bprice\s+target\b"
    r"|\b(?:initiates?|initiated|resumes?|resumed)\b.{0,45}\b(?:with\s+(?:a\s+)?|at\s+)"
    r"(?:buy|outperform|overweight|strong\s+buy)\b"
    r"|\bprice\s+target\s+(?:raised|lifted|increased|hiked|boosted)\b"
    r"|\b(?:analyst|brokerage|street)\s+upgrade\b"
    r")",
    re.IGNORECASE,
)

ANALYST_DOWNGRADE_RE: Final[re.Pattern[str]] = re.compile(
    r"(?:"
    r"\b(?:downgrades?|downgraded)\b.{0,55}\b(?:to\s+(?:sell|underperform|underweight|hold|neutral|"
    r"reduce|market\s+perform|equal[\s-]weight)|rating|stock|shares)\b"
    r"|\b(?:cuts?|cut|lowers?|lowered|reduces?|reduced|trims?|trimmed|slashes?|slashed)\b.{0,35}\bprice\s+target\b"
    r"|\b(?:initiates?|initiated|resumes?|resumed)\b.{0,45}\b(?:with\s+(?:a\s+)?|at\s+)"
    r"(?:sell|underperform|underweight)\b"
    r"|\bprice\s+target\s+(?:cut|lowered|reduced|trimmed|slashed)\b"
    r"|\b(?:analyst|brokerage|street)\s+downgrade\b"
    r")",
    re.IGNORECASE,
)

_PRODUCT_NOUN_PHRASE: Final[str] = (
    r"(?:a\s+|an\s+|its\s+|the\s+|new\s+|next[\s-]generation\s+|flagship\s+|commercial\s+|"
    r"ai\s+|cloud\s+|enterprise\s+|inference\s+|autonomous\s+|electric\s+){0,5}"
    r"(?:product|products|platform|chip|chips|processor|device|devices|service|services|"
    r"software|system|systems|model|models|tool|tools|solution|solutions|lineup|feature|features|"
    r"version|hardware|vehicle|vehicles|drug|therapy|medicine)"
)

PRODUCT_MILESTONE_POS_RE: Final[re.Pattern[str]] = re.compile(
    rf"(?:"
    rf"\b(?:launches?|launched|unveils?|unveiled|introduces?|introduced|rolls?\s+out)\s+{_PRODUCT_NOUN_PHRASE}\b"
    rf"|\b(?:commercial\s+launch|general\s+availability|product\s+launch|new\s+product|"
    rf"first\s+commercial|milestone\s+achieved|patent\s+granted|ce\s+mark|"
    rf"commercial\s+deployment|production\s+ramp|tape[\s-]out)\b"
    rf")",
    re.IGNORECASE,
)

PRODUCT_MILESTONE_NEG_RE: Final[re.Pattern[str]] = re.compile(
    r"\b(?:product\s+recall|safety\s+recall|recalls?\s+[\d,]+\s+|halts?\s+production|"
    r"delays?\s+(?:product\s+)?launch|production\s+halt)\b",
    re.IGNORECASE,
)

PRODUCT_MILESTONE_RE: Final[re.Pattern[str]] = re.compile(
    rf"(?:{PRODUCT_MILESTONE_POS_RE.pattern})|(?:{PRODUCT_MILESTONE_NEG_RE.pattern})",
    re.IGNORECASE,
)

LAWSUIT_REGULATORY_RE: Final[re.Pattern[str]] = re.compile(
    r"\b(?:lawsuits?|class[\s-]action|litigation|sued|sues|subpoena|sec\s+(?:investigation|probe|charges?|inquiry)|"
    r"doj\s+(?:investigation|probe|suit|antitrust)|ftc\s+(?:suit|investigation|blocks?|challenges?|probe)|"
    r"antitrust\s+(?:suit|probe|investigation|action|clearance)|"
    r"regulatory\s+(?:probe|investigation|penalty|fine|action|sanction|enforcement|warning\s+letter)|"
    r"consent\s+decree|indictment|whistleblower|patent\s+infringement\s+(?:suit|lawsuit)|"
    r"data\s+breach\s+investigation)\b",
    re.IGNORECASE,
)

LAWSUIT_REGULATORY_POS_RE: Final[re.Pattern[str]] = re.compile(
    r"\b(?:lawsuit\s+dismissed|dismisses?\s+lawsuit|antitrust\s+clearance|"
    r"cleared\s+of\s+(?:wrongdoing|antitrust)|wins?\s+patent\s+(?:suit|lawsuit|dispute))\b",
    re.IGNORECASE,
)

LAWSUIT_REGULATORY_NEG_RE: Final[re.Pattern[str]] = re.compile(
    r"\b(?:class[\s-]action|sued|sues|subpoena|sec\s+(?:investigation|probe|charges?|inquiry)|"
    r"doj\s+(?:investigation|probe|suit)|ftc\s+(?:suit|investigation|blocks?|challenges?|probe)|"
    r"antitrust\s+(?:suit|probe|investigation|action)|"
    r"regulatory\s+(?:probe|investigation|penalty|fine|action|sanction|enforcement|warning\s+letter)|"
    r"consent\s+decree|indictment|whistleblower|patent\s+infringement\s+(?:suit|lawsuit)|"
    r"data\s+breach\s+investigation)\b",
    re.IGNORECASE,
)

FINANCING_DILUTION_RE: Final[re.Pattern[str]] = re.compile(
    r"\b(?:secondary\s+offering|public\s+offering\s+of\s+(?:common\s+)?(?:stock|shares)|"
    r"follow[\s-]on\s+(?:equity\s+)?offering|at[\s-]the[\s-]market\s+(?:equity\s+)?offering|"
    r"atm\s+(?:equity\s+)?(?:program|offering)|registered\s+direct\s+offering|"
    r"private\s+placement|equity\s+offering|share\s+offering|stock\s+offering|"
    r"convertible\s+(?:senior\s+)?notes?\s+offering|shelf\s+registration|s[\s-]3\s+filing|"
    r"dilutive\s+financing|"
    r"(?:prices?|announces?|launches?|files?\s+for)\s+\$?[\d.,]+\s*(?:million|billion|m|b)?\s*"
    r"(?:secondary|public|follow[\s-]on|equity|common\s+stock|share|convertible\s+notes?)\s+offering)\b",
    re.IGNORECASE,
)

BUYBACK_CAPITAL_RETURN_RE: Final[re.Pattern[str]] = re.compile(
    r"\b(?:share\s+repurchase|stock\s+repurchase|buyback\s+program|share\s+buyback|stock\s+buyback|"
    r"repurchase\s+authorization|accelerated\s+share\s+repurchase|"
    r"authorizes?\s+\$?[\d.,]+\s*(?:million|billion|m|b)?\s*(?:buyback|share\s+repurchase|stock\s+repurchase)|"
    r"(?:raises?|raised|increases?|increased|boosts?|boosted|hikes?|hiked|initiates?|initiated)\s+"
    r"(?:its\s+|quarterly\s+|annual\s+)?dividend|"
    r"dividend\s+(?:hike|increase|boost|cut|reduction|suspension|eliminated)|"
    r"special\s+dividend|"
    r"(?:cuts?|cut|lowers?|lowered|suspends?|suspended|eliminates?|eliminated)\s+"
    r"(?:its\s+|quarterly\s+|annual\s+)?dividend)\b",
    re.IGNORECASE,
)

BUYBACK_CAPITAL_RETURN_NEG_RE: Final[re.Pattern[str]] = re.compile(
    r"\b(?:(?:cuts?|cut|lowers?|lowered|suspends?|suspended|eliminates?|eliminated)\s+"
    r"(?:its\s+|quarterly\s+|annual\s+)?dividend|"
    r"dividend\s+(?:cut|reduction|suspension|eliminated))\b",
    re.IGNORECASE,
)

BUYBACK_CAPITAL_RETURN_POS_RE: Final[re.Pattern[str]] = re.compile(
    r"\b(?:share\s+repurchase|stock\s+repurchase|buyback\s+program|share\s+buyback|stock\s+buyback|"
    r"repurchase\s+authorization|accelerated\s+share\s+repurchase|"
    r"authorizes?\s+\$?[\d.,]+\s*(?:million|billion|m|b)?\s*(?:buyback|share\s+repurchase|stock\s+repurchase)|"
    r"(?:raises?|raised|increases?|increased|boosts?|boosted|hikes?|hiked|initiates?|initiated)\s+"
    r"(?:its\s+|quarterly\s+|annual\s+)?dividend|"
    r"dividend\s+(?:hike|increase|boost)|special\s+dividend)\b",
    re.IGNORECASE,
)

MANAGEMENT_INCIDENT_RE: Final[re.Pattern[str]] = re.compile(
    r"\b(?:(?:ceo|cfo|chief\s+executive|chief\s+financial\s+officer)\s+"
    r"(?:resigns?|resigned|steps?\s+down|stepped\s+down|ousted|fired|departs?|departed|departure|terminated)|"
    r"executive\s+(?:departure|resignation|ouster)|"
    r"accounting\s+(?:restatement|irregularities|errors?)|restates?\s+(?:financial|earnings|results)|"
    r"material\s+weakness|internal\s+control\s+weakness|auditor\s+resigns?|"
    r"cyberattack|ransomware\s+attack|plant\s+explosion|facility\s+shutdown|factory\s+fire|"
    r"mass\s+layoffs?|workforce\s+reduction|strikes?\s+halt|going\s+concern\s+(?:warning|doubt)|"
    r"bankruptcy|chapter\s+11)\b",
    re.IGNORECASE,
)

FDA_CLINICAL_EVENT_RE: Final[re.Pattern[str]] = re.compile(
    r"\b(?:fda|pdufa|advisory\s+committee|adcom|odac|complete\s+response\s+letter|crl|"
    r"clinical\s+trial|phase\s*(?:1|2|3|i|ii|iii|1\/2|2\/3|2a|2b|3a|3b)|phase\s+(?:one|two|three)|"
    r"pivotal\s+(?:trial|study|data|readout)|topline\s+(?:data|results|readout)|primary\s+endpoint|"
    r"s?bla|s?nda|biologics\s+license\s+application|new\s+drug\s+application|"
    r"ind\s+(?:clearance|application|hold)|clinical\s+hold|fast\s+track\s+designation|"
    r"breakthrough\s+therapy|orphan\s+drug\s+designation|priority\s+review|accelerated\s+approval)\b",
    re.IGNORECASE,
)

FDA_CLINICAL_POS_RE: Final[re.Pattern[str]] = re.compile(
    r"\b(?:fda\s+approv(?:es|ed|al)|"
    r"grants?\s+(?:fda\s+)?(?:approval|accelerated\s+approval|breakthrough\s+therapy|"
    r"fast\s+track|priority\s+review|orphan\s+drug)|"
    r"(?:meets?|met|achieves?|achieved)\s+primary\s+endpoint|"
    r"positive\s+(?:topline|phase\s*[123i]+|pivotal|clinical)|"
    r"votes?\s+in\s+favor|favorable\s+vote|ind\s+clearance)\b",
    re.IGNORECASE,
)

FDA_CLINICAL_NEG_RE: Final[re.Pattern[str]] = re.compile(
    r"\b(?:complete\s+response\s+letter|crl|clinical\s+hold|refusal\s+to\s+file|"
    r"fda\s+(?:rejects?|rejected|declines?|declined|warning\s+letter)|"
    r"(?:fails?\s+to\s+meet|missed|misses?)\s+primary\s+endpoint|"
    r"(?:halts?|halted|terminates?|terminated|discontinues?|discontinued)\s+(?:clinical\s+)?trial|"
    r"serious\s+adverse\s+event|safety\s+concern|negative\s+vote|votes?\s+against|"
    r"unfavorable\s+review|deficiencies\s+identified)\b",
    re.IGNORECASE,
)

BINARY_SIGNAL_PATTERNS: Final[tuple[tuple[str, re.Pattern[str]], ...]] = (
    ("signal:fda_review_or_pdufa", re.compile(r"\b(?:fda|pdufa)\b", re.IGNORECASE)),
    ("signal:advisory_committee_odac", re.compile(r"\b(?:advisory\s+committee|adcom|odac)\b", re.IGNORECASE)),
    (
        "signal:phase2_phase3_clinical_readout",
        re.compile(
            r"\b(?:phase\s*(?:2|3|ii|iii|2\/3|2a|2b|3a|3b)|phase\s+(?:two|three)|"
            r"clinical\s+trial(?:\s+(?:readout|results|data|update))?|"
            r"pivotal\s+(?:trial|study|readout|data)|topline\s+(?:data|results|readout)|primary\s+endpoint)\b",
            re.IGNORECASE,
        ),
    ),
    (
        "signal:bla_nda_filing",
        re.compile(
            r"\b(?:s?bla|s?nda|biologics\s+license\s+application|new\s+drug\s+application)\b",
            re.IGNORECASE,
        ),
    ),
    (
        "signal:complete_response_letter_or_clinical_hold",
        re.compile(r"\b(?:complete\s+response\s+letter|crl|clinical\s+hold|refusal\s+to\s+file)\b", re.IGNORECASE),
    ),
)


def match_binary_fda_signals(text: str) -> list[str]:
    """Return ordered binary clinical/FDA risk signal tags matched in ``text``."""
    if not text.strip():
        return []
    return [tag for tag, pattern in BINARY_SIGNAL_PATTERNS if pattern.search(text)]
