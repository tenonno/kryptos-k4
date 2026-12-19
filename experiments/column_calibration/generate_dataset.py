#!/usr/bin/env python3
"""
Independent generator for the Column-Only Extended Calibration (pre-registered simulation, not blind).

Generates 80 fresh independent positive/null pairs (160 cases total):
- 80 distinct natural 97-letter English passages (zero overlap with blind_mode9, zero K4 references).
- Balanced across the 4 double-columnar width pairs: 20 each of (7,8), (8,9), (9,10), (10,11).
- Each positive draws uniformly from the remaining schedule dimensions:
    alphabet in {STD, KRYPTOS}, mode in {0:Vig, 1:Beau, 2:Var}, period in 5..=12,
    sub_on_ct in {False, True}, invert in {False, True},
    uniform random column orders and uniform random A-Z periodic key.
- Each paired null control is an independent non-identical shuffle of its paired positive's
  97-letter ciphertext, paired with the same 24-letter crib (positions 21..34 and 63..74).
- Deterministic from a pre-frozen master seed (`MASTER_DATASET_SEED`), with pre-frozen
  randomized trial order for the 80 pairs and within-pair positive/null execution order.
"""

from __future__ import annotations

import hashlib
import json
import random
from pathlib import Path

N = 97
STD_ALPHABET = "ABCDEFGHIJKLMNOPQRSTUVWXYZ"
KRYPTOS_ALPHABET = "KRYPTOSABCDEFGHIJLMNQUVWXZ"
WIDTH_PAIRS = [(7, 8), (8, 9), (9, 10), (10, 11)]
MASTER_DATASET_SEED = 2026120701

# 80 fresh, distinct, natural 97-letter English passages (A-Z only), zero overlap with blind_mode9.
RAW_PASSAGES = [
    # 1-10: Astronomy, weather, earth sciences
    "WINTERCONSTELLATIONSRISEABOVESNOWYRIDGESASTHECLEARMOUNTAINAIRCOOLSUNDERTHEBRIGHTCRESCENTMOONLIGHT",
    "STEADYTRADEWINDSPUSHEDWOODENCLIPPERSHIPSACROSSTHEWIDEATLANTICOCEANTOWARDDISTANTISLANDTRADINGPORTS",
    "VOLCANICASHSETTLEDACROSSFERTILEVALLEYSENRICHINGTHESOILFORCENTURIESOFABUNDANTHARVESTSANDORCHARDSOK",
    "SOLARECLIPSESCASTSHARPSHADOWSACROSSCONTINENTSALLOWINGOBSERVERSTOSTUDYCORONALSTREAMERSWITHCLARITYY",
    "TIDALCURRENTSFLOWTHROUGHNARROWCOASTALSTRAITSCARRYINGRICHUTRIENTSTHATSUSTAINDENSEKELPFORESTSANDBIR",
    "GLACIALSTREAMSGRINDGRANITEBOULDERSINTOFINESILTTURNINGHIGHALPINELAKESABRIGHTTURQUOISECOLORINSUMMER",
    "AURORALCURTAINSSHIMMEREDGREENANDVIOLETABOVETHEFROZENTUNDRAWHILESOLARWINDCHARGEDTHEUPPERATMOSPHERE",
    "DESERTDUNESSHIFTSLOWLYUNDERSTEADYNORTHWINDSBURYINGOLDSTONEWELLSANDEXPOSINGWEATHEREDCLAYFRAGMENTSS",
    "MONSOONCLOUDSTOWEREDOVERCOASTALPLAINSEVERYJUNEBREAKINGTHELONGDRYSEASONWITHWARMTHUNDERINGRAINFALLS",
    "DEEPSEAEXPLORERSMAPPEDHYDROTHERMALVENTSALONGOCEANRIDGESWHEREHEATLOVINGBACTERIATHRIVEINTHEDARKNESS",
    # 11-20: Crafts, engineering, architecture
    "STONEBUILDERSCUTGRANITEBLOCKSBYHANDANDFITTEDTHEMTOGETHERWITHOUTMORTARSOHIGHWALLSSURVIVEDQUAKESNOW",
    "GLASSBLOWERSTURNEDMOLTENSANDONIRONPIPESUNTILCLEARVESSELSTHINSHEETSOFLIGHTEMERGEDFROMHOTBRICKOVENS",
    "WEAVERSDYEDFINEWOOLYARNWITHWALNUTHULLSANDMADDERROOTSBEFOREWORKINGINTRICATEPATTERNSINTOWARMCLOAKSS",
    "CLOCKTOWERMECHANICSGREASEDBRASSGEARSANDADJUSTEDHEAVYPENDULUMSSOTHEBELLSTRUCKEVERYHOURWITHACCURACY",
    "BRIDGEENGINEERSANCHOREDSTEELCABLESINBEDROCKTOWERSHOLDINGTHEWIDEHIGHWAYSTEADYAGAINSTGALEFORCEWINDS",
    "SHIPWRIGHTSSTEAMEDLONGWHITEOAKPLANKSTOBENDTHEMSMOOTHLYAROUNDCURVEDRIBSFORMINGASTRONGWATERTIGHTHUL",
    "PAPERMAKERSLIFTEDTHINLINENPULPSCREENSOUTOFWOODENVATSPRESSINGEACHDAMPFELTINTOSMOOTHWRITINGSHEETSIN",
    "BOOKBINDERSSEWEDFOLDEDSIGNATURESWITHWAXEDLINENTHREADANDCOVEREDBOARDSWITHSUPPLELEATHERFORLIBRARIES",
    "COPPERSMITHSHAMMEREDFLATMETALDISKSINTODEEPKETTLESTINNINGTHEINSIDEWALLSTOPREVENTBITTERTASTESINFOOD",
    "VIOLINMAKERSSEASONEDSPRUCEWOODFORDECADESCARVINGARCHEDPLATESUNTILTHETONERANGWARMANDCLEARINCONCERTS",
    # 21-30: Nature, ecology, botany
    "OLDGROWTHREDWOODSCATCHCOASTALFOGINTHEIRHIGHNEEDLESDRIPPINGGALLONSOFFRESHWATERONTOTHEFERNFLOORBELO",
    "BEAVERFAMILIESPACKEDMUDANDWILLOWBRANCHESACROSSSHALLOWBROOKSCREATINGQUIETPONDSTHATSHELTEREDMINNOWS",
    "MONARCHBUTTERFLIESFOLLOWAUTUMNTHERMALSSOUTHWARDTHOUSANDSOFMILESTOROOSTINHIGHMOUNTAINFIRFORESTSNOW",
    "PRAIRIEGRASSESSENDDEEPFIBROUSROOTSDOWNTHROUGHDARKLOAMHOLDINGMOISTUREDURINGHOTWINDYSUMMERAFTERNOON",
    "CORALREEFSBUILDMASSIVELIMESTONESTRUCTURESOVERMILLENNIAPROVIDINGSHELTERFORCOUNTLESSCOLORFULSPECIES",
    "OWLSGLIDESILENTLYBETWEENDARKPINETRUNKSUSINGSOFTFEATHEREDGESANDKEENHEARINGTOLOCATEPREYUNDERTHESNOW",
    "MANGROVEROOTSTANGLEALONGBRACKISHSHORELINESTRAPPINGRIVERSILTANDPROTECTINGINLANDVILLAGESFROMSTORMSW",
    "SALMONSWIMUPSTREAMAGAINSTSWIFTWATERFALLSRETURNINGTOTHEEXACTGRAVELBEDSWHERTHEIRLIFEBEGANYEARSAGOIN",
    "HONEYBEESDANCEONDARKWAXCOMBSTOSHAREEXACTDIRECTIONANDDISTANCEOFFRESHCLOVERBLOSSOMSINTHEVALLEYBELOW",
    "LICHENSCOLONIZEBAREBASALTROCKSONWINDYMOUNTAINPEAKSSLOWLYBREAKINGMINERALSINTOTHEFIRSTLAYEROFSOILIN",
    # 31-40: History, navigation, trade
    "CARAVANMERCHANTSTRAVELEDBYNIGHTACROSSSTONYPLATEAUSGUIDINGCAMELSTRAINSBETWEENANCIENTOASISMARKETSON",
    "HARBORPILOTSREADCHANGINGWATERCOLORANDWAVEANGLESTONAVIGATEHEAVYCARGOSHIPSSAFELYOVERHIDDENSANDBARSS",
    "LIGHTHOUSEKEEPERSCLIMBEDSPIRALIRONSTAIRSATEVENINGTOTRIMWICKSOILANDKEEPTHETURNINGFRESNELLENSBRIGHT",
    "SCRIBEWORKSHOPSCOPIEDMEDICALTREATISESONVELLUMSCROLLSPRESERVINGOBSERVATIONSOFHERBSANDFEVERSFORAGES",
    "CANALWORKERSOPERATEDHEAVYTIMBERLOCKGATESLIFTINGCOALBARGESSTEADILYOVERHILLSINTOTHEINDUSTRIALVALLEY",
    "RAILWAYSURVEYORSCHAINEDGRADIENTSTHROUGHSTEEPCANYONSTOLAYIRONTRACKSCONNECTINGCOASTALPORTSANDMINESW",
    "POSTALRIDERSCHANGEDFRESHMOUNTSATROADSIDEINNSEVERYTENMILESCARRYINGSEALEDLETTERSACROSSWINTERPASSESA",
    "ASTRONOMYOBSERVATORIESRECORDEDPLANETTRANSITSACROSSSOLARDISKSMEASURINGTHEVASTSCALEOFTHESOLARSYSTEM",
    "MARKETBELLSRANGATSUNRISEOPENINGSTALLSOFFRESHBREADAPPLESCHEESEANDSPICESALONGTHECOBBLESTONESQUARESS",
    "COINMINTSSTRUCKSILVERPIECESWITHENGRAVEDSTEELDIESCHECKINGWEIGHTANDPURITYBEFORERELEASINGTHEMTOWARDS",
    # 41-50: Music, art, literature, everyday life
    "CHAMBERMUSICIANSREHEARSEDSLOWMOVEMENTSINACANDLELITROOMLISTENINGCLOSELYFOREVERYHARMONICOVERLAPHERE",
    "WATERCOLORPAINTERSLAYEREDTRANSPARENTBLUEWASHESONROUGHCOTTONPAPERTOSHOWMORNINGMISTOVERQUIETRIVERSA",
    "THEATERCARPENTERSBUILTPAINTEDCANVASFLATSONWOODENFRAMESCHANGINGCASTLEWALLSINTODARKFORESTSINSECONDS",
    "CHESSPLAYERSSTUDIEDENDGAMESTUDIESFORHOURSLEARNINGHOWASINGLEPAWNMOVECOULDDECIDETHEENTIRETOURNAMENT",
    "BAKERSSHAPEDFERMENTEDRYEDOUGHINWILLOWBASKETSBEFOREBAKINGCRUSTYLOAVESONHOTHEARTHSTONESBEFOREDAWNIN",
    "GARDENERSPRUNEDAPPLEBRANCHESINLATEWINTEROPENINGTHECANOPYSOSUNLIGHTREACHEDEVERYBLOSSOMINSPRINGTIME",
    "CALLIGRAPHERSGROUNDPINECHARCOALONSLATESTONESMIXINGSMOOTHBLACKINKFORBRUSHSTROKESONHANDMADERICEPAPE",
    "STORYTELLERSGATHEREDVILLAGERSAROUNDHEARTHFIRESINWINTERRECITINGOLDTALESOFVOYAGESANDCLEVERTRAVELERS",
    "PRINTINGPRESSESROLLEDINKEDLEADTYPEACROSSDAMPENEDPAPERPRODUCINGHUNDREDSOFCRISPNEWSPAPERSBYMORNINGA",
    "ORCHESTRACONDUCTORSSIGNALEDSOFTWOODWINDENTRIESWITHGENTLEHANDMOTIONSHOLDINGTHEAUDIENCEINQUIETWONDE",
    # 51-60: Science, math, medicine, technology
    "CHEMISTSDISTILLEDFRAGRANTESSENTIALOILSFROMCRUSHEDHERBSUSINGGLASSCOILSCOOLEDINCOLDMOUNTAINRUNWATER",
    "OPTICIANSPOLISHEDCURVEDLENSESWITHFINEABRASIVEPOWDERUNTILTELESCOPESRESOLVEDFAINTMOONSAROUNDJUPITER",
    "MATHEMATICIANSDISCOVEREDSIMPLEPATTERNSINPRIMENUMBERSUSINGCAREFULPROOFSANDENDLESSPATIENCEWITHPAPER",
    "BOTANISTSCOLLECTEDPRESSEDSPECIMENSONALPINEEXPEDITIONSLABELINGEACHFLOWERWITHELEVATIONDATEANDHABITA",
    "TELEGRAPHOPERATORSTAPPEDRHYTHMICMORSECODEPULSESALONGCOPPERWIRESSENDINGURGENTWEATHERWARNINGSFASTTO",
    "PHOTOGRAPHERSCOATEDGLASSPLATESWITHLIGHTSENSITIVESILVERSALTSCAPTURINGSHARPPORTRAITSOFMOUNTAINTOWNS",
    "METEOROLOGISTSTRACKEDBAROMETERREADINGSFROMDOZENSOFCOASTALSTATIONSPLOTTINGSTORMFRONTSONLARGEMAPSIN",
    "GEOLOGISTSCOREDDEEPSEDIMENTLAYERSBENEATHANCIENTLAKEBEDSREADINGTHOUSANDSOFYEARSOFCLIMATECHANGEHERE",
    "APOTHECARIESWEIGHEDDRIEDROOTSANDMINERALSALTSONBRASSBALANCESPREPARINGSOOTHINGTONICSFORWINTERCOUGHS",
    "BALLOONPILOTSHEATEDAIRWITHSTRAWFIRESRISINGGENTLYABOVEGREENFIELDSASQUIETWINDSCARRIEDTHEMTOWARDHILL",
    # 61-70: Geography, travel, seasons
    "AUTUMNMAPLELEAVESTURNEDCRIMSONANDGOLDALONGTHEWINDINGRIVERGORGEDRAWINGHIKERSFROMFARAWAYCOASTALCITI",
    "FISHERMENMENDEDHEMPNETSONSUNWARMEDPIERSWHILESEAGULLSCIRCLEDABOVETHERETURNINGWOODENTRAWLERSATNOONI",
    "SPRINGMELTWATERRUSHEDDOWNROCKYRAVINESSWELLINGTHEBROADVALLEYRIVERANDFLOODINGLOWMEADOWSFORMANYWEEKS",
    "SHEPHERDSGUIDEDWOOLLYFLOCKSUPHIGHMOUNTAINPASSESINJUNERETURNINGTOPROTECTEDLOWLANDPASTURESINOCTOBER",
    "SNOWFALLBLANKETEDTHEQUIETHARBORVILLAGEOVERNIGHTMUFFLINGFOOTSTEPSANDPAINTINGEVERYROOFTOPINBRIGHTSN",
    "FERRYBOATSCROSSEDFOGGYCHANNELSATDAWNRINGINGBRASSBELLSSOSMALLROWBOATSKNEWTHEIRCOURSEINLOWVISIBILIT",
    "ORCHARDWORKERSFILLEDWOVENBASKETSWITHRIPEPEARSANDPLUMSSTORINGTHEBESTFRUITINCOOLSTONECELLARSFORWINT",
    "HIKERSFOLLOWEDCAIRNSOFSTACKEDSLATEACROSSWINDYMOORSSTOPPINGBYCLEARSTREAMSFORBREADANDCHEDDARATNOONT",
    "TRAINPASSENGERSWATCHEDROLLINGWHEATFIELDSTURNINTOSTEEPPINEVALLEYSATTHELOCOMOTIVECLIMBEDTHEHIGHSADD",
    "SAILBOATSLINEDTHEPROTECTEDCOVEATEVENINGTHEIRWHITEHULLSREFLECTEDSTILLINTHEGLASSYBLUEWATERATDUSKNOW",
    # 71-80: Architecture, libraries, daily craft
    "ARCHIVISTSCATALOGUEDCENTURYOLDLANDDEEDSANDHANDDRAWNMAPSSTORINGTHEMINACIDFREEBOXESAWAYFROMSUNLIGHT",
    "STONEBRIDGESARCHEDOVERMILLPONDSWHEREWOODENWATERWHEELSTURNEDHEAVYGRANITESTONESTOMILLFRESHFLOURDAYS",
    "BELLFOUNDERSPOUREDMOLTENBRONZEINTOCLAYMOLDSBURIEDINDEEPPITSWAITINGDAYSFORTHESLOWCOOLINGTOCOMPLETE",
    "CANDLEMAKERSDIPPEDBRAIDEDCOTTONWICKSINWARMBEESWAXDOZENSOFTIMESBUILDINGSTRAIGHTTAPERSFORWINTERNIGH",
    "COOPERSFITTEDOAKSTAVESINTOIRONHOOPSTIGHTENINGTHEMUNTILHEAVYBARRELSHELDAPPLECIDERWITHOUTASINGLEDRP",
    "QUILTERSPIECEDBRIGHTCALICOSCRAPSINTOSTARPATTERNSSTITCHINGWARMLAYERSFORLONGFROSTYNORTHERNWINTERSIT",
    "FOUNDRYWORKERSPOUREDGLOWINGIRONINTOSANDMOLDSTOCASTORNATERAILINGSANDSTRONGGEARSFORFACTORIESAROUNDT",
    "WHEELWRIGHTSSHRUNKHEATEDIRONTIRESONTOWOODENSPOKEWHEELSCOOLINGTHEMQUICKLYWITHWATERTOLOCKTHEJOINTSI",
    "TANNERSCUREDTHICKHIDESINOAKBARKVATSFORMONTHSPRODUCINGTOUGHWATERPROOFLEATHERFORBOOTSANDSADDLESHERE",
    "MASONSLAIDBRICKCHIMNEYSWITHPLUMBLINESANDLEVELSSOSMOKECLEAREDEVERYHEARTHCLEANLYEVENINSTORMYWEATHER",
]


def normalize_to_97(passages: list[str]) -> list[str]:
    """Validate every passage is strictly 97 A-Z characters (no silent truncation!)."""
    out = []
    for idx, p in enumerate(passages):
        assert all("A" <= ch <= "Z" for ch in p), f"Passage {idx} has non A-Z char"
        assert len(p) == N, f"Passage {idx} len={len(p)} != {N}: {p}"
        out.append(p)
    assert len(out) == 80, f"Expected 80 passages, got {len(out)}"
    assert len(set(out)) == 80, "Duplicate passage detected"
    return out


def invert_perm(perm: list[int]) -> list[int]:
    inv = [0] * len(perm)
    for i, v in enumerate(perm):
        inv[v] = i
    return inv


def columnar_perm(n: int, width: int, col_order: list[int]) -> list[int]:
    out: list[int] = []
    for col in col_order:
        idx = col
        while idx < n:
            out.append(idx)
            idx += width
    return out


def build_double_col_route(
    widths: tuple[int, int],
    order_a: list[int],
    order_b: list[int],
    invert: bool,
) -> list[int]:
    a = columnar_perm(N, widths[0], order_a)
    b = columnar_perm(N, widths[1], order_b)
    f = [a[b[i]] for i in range(N)]
    return invert_perm(f) if invert else f


def encrypt_periodic_double_col(
    plaintext: str,
    f: list[int],
    alphabet: str,
    mode: int,
    key: str,
    sub_on_ct: bool,
) -> str:
    idx_map = {ch: i for i, ch in enumerate(alphabet)}
    period = len(key)
    ct = [""] * N
    for i in range(N):
        p = idx_map[plaintext[i]]
        pos = f[i] if sub_on_ct else i
        k = idx_map[key[pos % period]]
        if mode == 0:
            c = (p + k) % 26
        elif mode == 1:
            c = (k - p) % 26
        elif mode == 2:
            c = (p - k) % 26
        else:
            raise ValueError(f"Invalid mode: {mode}")
        ct[f[i]] = alphabet[c]
    return "".join(ct)


def decrypt_periodic_double_col(
    ciphertext: str,
    f: list[int],
    alphabet: str,
    mode: int,
    key: str,
    sub_on_ct: bool,
) -> str:
    idx_map = {ch: i for i, ch in enumerate(alphabet)}
    period = len(key)
    pt = [""] * N
    for i in range(N):
        c = idx_map[ciphertext[f[i]]]
        pos = f[i] if sub_on_ct else i
        k = idx_map[key[pos % period]]
        if mode == 0:
            p = (c - k) % 26
        elif mode == 1:
            p = (k - c) % 26
        elif mode == 2:
            p = (c + k) % 26
        else:
            raise ValueError(f"Invalid mode: {mode}")
        pt[i] = alphabet[p]
    return "".join(pt)


def extract_crib(pt: str) -> str:
    return pt[21:34] + pt[63:74]


def schedule_id_from_params(
    w_idx: int, use_kry: bool, mode: int, period: int, sub_on_ct: bool, invert: bool
) -> int:
    return (
        ((((w_idx * 2 + int(use_kry)) * 3 + mode) * 8 + (period - 5)) * 2 + int(sub_on_ct)) * 2
        + int(invert)
    )


def sha256_file(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def main() -> None:
    base_dir = Path(__file__).resolve().parent
    data_dir = base_dir / "dataset"
    data_dir.mkdir(parents=True, exist_ok=True)

    # Check zero overlap with blind_mode9 passages
    bm9_gen = base_dir.parent / "blind_mode9" / "generate_blind_mode9.py"
    bm9_text = bm9_gen.read_text(encoding="utf-8") if bm9_gen.exists() else ""

    passages = normalize_to_97(RAW_PASSAGES)
    for idx, p in enumerate(passages):
        assert p not in bm9_text, f"Passage {idx} overlaps with blind_mode9!"

    rng = random.Random(MASTER_DATASET_SEED)
    shuffled_passages = list(passages)
    rng.shuffle(shuffled_passages)

    # Balanced 20 pairs per width pair (80 pairs total)
    width_assignments = [0] * 20 + [1] * 20 + [2] * 20 + [3] * 20
    rng.shuffle(width_assignments)

    pairs = []
    seen_routes: set[tuple[int, ...]] = set()
    seen_cts: set[str] = set()

    for pair_idx in range(80):
        pt = shuffled_passages[pair_idx]
        w_idx = width_assignments[pair_idx]
        widths = WIDTH_PAIRS[w_idx]

        while True:
            use_kry = bool(rng.randrange(2))
            mode = rng.randrange(3)
            period = rng.randint(5, 12)
            sub_on_ct = bool(rng.randrange(2))
            invert = bool(rng.randrange(2))
            order_a = list(range(widths[0]))
            order_b = list(range(widths[1]))
            rng.shuffle(order_a)
            rng.shuffle(order_b)
            f = build_double_col_route(widths, order_a, order_b, invert)
            ft = tuple(f)
            if ft in seen_routes:
                continue
            alphabet = KRYPTOS_ALPHABET if use_kry else STD_ALPHABET
            key = "".join(rng.choice(STD_ALPHABET) for _ in range(period))
            ct = encrypt_periodic_double_col(pt, f, alphabet, mode, key, sub_on_ct)
            if ct in seen_cts:
                continue
            pt_back = decrypt_periodic_double_col(ct, f, alphabet, mode, key, sub_on_ct)
            assert pt_back == pt
            seen_routes.add(ft)
            seen_cts.add(ct)
            break

        # Independent shuffled null control (preserves ciphertext letter multiset, same crib)
        chars = list(ct)
        while True:
            rng.shuffle(chars)
            null_ct = "".join(chars)
            if null_ct != ct and null_ct not in seen_cts:
                seen_cts.add(null_ct)
                break

        crib = extract_crib(pt)
        sched_id = schedule_id_from_params(w_idx, use_kry, mode, period, sub_on_ct, invert)

        # Within-pair execution order randomized and pre-frozen
        null_first = bool(rng.randrange(2))

        pair_id = f"pair_{pair_idx + 1:02d}"
        pos_id = f"{pair_id}_pos"
        null_id = f"{pair_id}_null"

        pairs.append(
            {
                "pair_id": pair_id,
                "pair_index": pair_idx,
                "null_first": null_first,
                "positive": {
                    "id": pos_id,
                    "label": "positive",
                    "plaintext": pt,
                    "ciphertext": ct,
                    "crib": crib,
                    "width_idx": w_idx,
                    "widths": list(widths),
                    "use_kry": use_kry,
                    "alphabet": alphabet,
                    "mode": mode,
                    "period": period,
                    "key": key,
                    "sub_on_ct": sub_on_ct,
                    "invert": invert,
                    "schedule_id": sched_id,
                    "order_a": order_a,
                    "order_b": order_b,
                },
                "null": {
                    "id": null_id,
                    "label": "null_shuffle",
                    "source_id": pos_id,
                    "plaintext": None,
                    "ciphertext": null_ct,
                    "crib": crib,
                },
            }
        )

    # Pre-freeze randomized pair execution order
    trial_order = [p["pair_id"] for p in pairs]
    rng.shuffle(trial_order)

    # Write public.tsv (ordered by trial_order and null_first, no ground truth labels)
    by_pair = {p["pair_id"]: p for p in pairs}
    tsv_lines = ["case_id\tpair_id\tciphertext\tcrib"]
    for pid in trial_order:
        pr = by_pair[pid]
        order = (pr["null"], pr["positive"]) if pr["null_first"] else (pr["positive"], pr["null"])
        for c in order:
            tsv_lines.append(f"{c['id']}\t{pid}\t{c['ciphertext']}\t{c['crib']}")

    public_path = data_dir / "public.tsv"
    truth_path = data_dir / "truth.json"
    order_path = data_dir / "trial_order.json"

    public_path.write_text("\n".join(tsv_lines) + "\n", encoding="utf-8")
    truth_path.write_text(
        json.dumps(
            {
                "study_type": "pre_registered_simulation_not_examiner_blind",
                "master_dataset_seed": MASTER_DATASET_SEED,
                "num_pairs": len(pairs),
                "width_pairs": [list(w) for w in WIDTH_PAIRS],
                "pairs": pairs,
            },
            indent=2,
        )
        + "\n",
        encoding="utf-8",
    )
    order_path.write_text(
        json.dumps(
            {
                "master_dataset_seed": MASTER_DATASET_SEED,
                "trial_order": trial_order,
                "within_pair_null_first": {p["pair_id"]: p["null_first"] for p in pairs},
            },
            indent=2,
        )
        + "\n",
        encoding="utf-8",
    )

    print(f"Generated {len(pairs)} paired trials (160 cases).")
    print(f"public.tsv      SHA256: {sha256_file(public_path)}")
    print(f"truth.json      SHA256: {sha256_file(truth_path)}")
    print(f"trial_order.json SHA256: {sha256_file(order_path)}")


if __name__ == "__main__":
    main()
