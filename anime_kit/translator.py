from functools import lru_cache
import re
import unicodedata
import torch

from .safety import filtrar_prompt_seguro

_TRADUCTOR_CPU = None
_TOKENIZER_CPU = None

_STOPWORDS_EN = frozenset({
    "a", "an", "the", "and", "or", "of", "in", "on", "at", "to", "for", "with",
    "from", "by", "is", "are", "was", "were", "be", "been", "being", "she", "he",
    "it", "they", "them", "her", "his", "their", "this", "that", "very", "just",
    "some", "into", "out", "over", "under", "around", "while", "during",
})

_STOPWORDS_ES = frozenset({
    "el", "la", "los", "las", "un", "una", "unos", "unas", "de", "del", "al",
    "a", "en", "con", "sin", "por", "para", "sobre", "entre", "hacia", "desde",
    "que", "como", "muy", "mas", "poco", "algo", "su", "sus", "mi", "tu", "y", "o",
})

_RE_ESPACIOS = re.compile(r"\s+")
_RE_PARTES_EN = re.compile(r"[,;/]+")
_RE_TOKENS_EN = re.compile(r"[a-z0-9'-]+")
_PATRONES_CACHE = {}


def _sin_tildes(texto):
    decomp = unicodedata.normalize("NFD", texto)
    return "".join(ch for ch in decomp if unicodedata.category(ch) != "Mn")


def _normalizar_texto(texto):
    limpio = _sin_tildes((texto or "").lower())
    return _RE_ESPACIOS.sub(" ", limpio).strip()


def _normalizar_claves_dict(diccionario):
    """Normaliza claves sin modificar los valores originales."""
    normalizado = {}
    for clave, valor in diccionario.items():
        clave_norm = _normalizar_texto(clave)
        if clave_norm:
            normalizado[clave_norm] = valor
    return normalizado


def _resolver_cadena_con_ciclos(clave_inicial, mapa, visitados=None):
    if visitados is None:
        visitados = set()
    if clave_inicial in visitados:
        return []
    visitados.add(clave_inicial)

    valor = mapa.get(clave_inicial, "")
    partes = [p.strip() for p in str(valor).split(",") if p.strip()]
    resultado = []

    for parte in partes:
        parte_norm = _normalizar_texto(parte)
        if parte_norm in mapa and parte_norm != clave_inicial:
            expandido = _resolver_cadena_con_ciclos(
                parte_norm, mapa, set(visitados)
            )
            if expandido:
                resultado.extend(expandido)
                continue
        resultado.append(parte)

    return list(dict.fromkeys(resultado))


def _resolver_cadenas_internas(diccionario):
    """Expande referencias internas en español evitando ciclos A -> B -> A."""
    base = _normalizar_claves_dict(diccionario)
    resuelto = {}
    for clave in base:
        expandido = _resolver_cadena_con_ciclos(clave, base)
        resuelto[clave] = ", ".join(expandido) if expandido else base[clave]
    return resuelto


def _limpiar_restante_es(texto):
    palabras = [
        p.strip(" ,.;:!?¿¡")
        for p in _RE_ESPACIOS.split(texto or "")
        if p.strip(" ,.;:!?¿¡") and p.strip(" ,.;:!?¿¡") not in _STOPWORDS_ES
    ]
    return " ".join(palabras)


DICCIONARIO_SFW_ES = {
    "plano general": "full body",
    "cuerpo completo": "full body",
    "plano medio": "upper body",
    "medio cuerpo": "upper body",
    "primer plano": "close-up, portrait",
    "retrato": "portrait, upper body",
    "desde arriba": "from above, high angle",
    "desde abajo": "from below, low angle",
    "vista lateral": "profile, side view",
    "de espaldas": "from behind, back",
    "enfoque suave": "depth of field, bokeh",
    "simetria": "symmetrical",
    "centrado": "centered",
    "sentada": "sitting",
    "sentado": "sitting",
    "de pie": "standing",
    "caminando": "walking",
    "corriendo": "running",
    "saltando": "jumping",
    "arrodillada": "kneeling",
    "acostada": "lying, on back",
    "apoyada": "leaning",
    "estirandose": "stretching",
    "saludando": "waving",
    "bailando": "dancing",
    "girando": "spinning",
    "leyendo": "reading, book",
    "durmiendo": "sleeping, eyes closed",
    "tomando cafe": "holding cup, drinking",
    "brazos cruzados": "crossed arms",
    "manos en caderas": "hands on hips",
    "manos en bolsillos": "hands in pockets",
    "mirando a camara": "looking at viewer",
    "mirando hacia arriba": "looking up",
    "mirando hacia abajo": "looking down",
    "mirando a un lado": "looking away",
    "cabeza inclinada": "head tilt",
    "sonrisa": "smile",
    "sonrisa suave": "gentle smile, light blush",
    "sonrisa timida": "shy, light blush, smile",
    "risa": "laughing, open mouth",
    "seria": "serious, expressionless",
    "enojada": "annoyed, pout",
    "puchero": "pout",
    "sorprendida": "surprised, wide eyes",
    "triste": "sad, downcast eyes",
    "cansada": "exhausted, half-closed eyes",
    "sonrojada": "blush, embarrassed",
    "guino": "wink",
    "ojos cerrados": "closed eyes",
    "uniforme escolar": "school uniform, blazer, pleated skirt",
    "vestido": "dress",
    "vestido blanco": "white dress",
    "vestido negro": "black dress",
    "vestido rojo": "red dress",
    "vestido azul": "blue dress",
    "traje de bano": "swimsuit",
    "bikini": "bikini",
    "falda": "skirt",
    "falda plisada": "pleated skirt",
    "pantalones cortos": "shorts",
    "jeans": "denim, pants",
    "chaqueta": "jacket",
    "sudadera": "hoodie",
    "sueter": "sweater, knitwear",
    "abrigo": "coat",
    "camisa": "shirt",
    "blusa": "blouse",
    "delantal": "apron",
    "medias": "socks",
    "calcetines largos": "thighhighs",
    "medias negras": "pantyhose, black pantyhose",
    "botas": "boots",
    "zapatos": "shoes",
    "sandalias": "sandals",
    "descalza": "barefoot",
    "guantes": "gloves",
    "bufanda": "scarf",
    "sombrero": "hat",
    "boina": "beret",
    "auriculares": "headphones",
    "lentes": "glasses",
    "collar": "necklace",
    "gargantilla": "choker",
    "lazo": "ribbon",
    "pelo largo": "long hair",
    "pelo corto": "short hair",
    "coletas": "twintails",
    "cola de caballo": "ponytail",
    "trenza": "braid",
    "flequillo": "bangs",
    "pelo suelto": "flowing hair",
    "cabello mojado": "wet hair",
    "brillo en el cabello": "hair ornament, shiny hair",
    "playa": "beach, ocean, sand, waves",
    "mar": "ocean, sea, horizon",
    "ciudad": "cityscape, street, buildings",
    "calle": "street, urban, crosswalk",
    "bosque": "forest, trees, foliage",
    "montana": "mountains, landscape, sky",
    "cafeteria": "cafe, coffee shop, interior",
    "aula": "classroom, school, chalkboard",
    "habitacion": "bedroom, indoors, cozy",
    "azotea": "rooftop, sky, fence",
    "estacion de tren": "train station, platform",
    "parque": "park, bench, trees",
    "jardin": "garden, flowers, path",
    "biblioteca": "library, bookshelves, interior",
    "festival": "festival, lanterns, crowd",
    "escenario": "stage, spotlight, concert",
    "fondo limpio": "simple background, clean background",
    "fondo blanco": "white background",
    "fondo oscuro": "dark background",
    "atardecer": "sunset, golden hour, warm lighting",
    "amanecer": "sunrise, morning light, soft rays",
    "dia": "daytime, blue sky, daylight",
    "tarde": "afternoon, warm light",
    "noche": "night, moonlight, stars",
    "lluvia": "rain, wet, umbrella, reflections",
    "lluvia ligera": "light rain, drizzle, wet",
    "nieve": "snow, winter, cold",
    "niebla": "fog, mist, atmospheric",
    "nublado": "cloudy, overcast",
    "soleado": "sunny, bright, lens flare",
    "luz natural": "natural lighting, soft daylight",
    "contraluz": "backlighting, rim light, silhouette",
    "neon": "neon lights, cyberpunk, vibrant",
    "luces calidas": "warm lighting, cozy, lanterns",
    "sombras suaves": "soft shadows",
    "acuarela": "watercolor, painting, soft edges",
    "estilo retro": "retro artstyle, 1990s anime, vhs",
    "captura de anime": "anime screencap, cel shading",
    "brillo": "sparkle, glinting, glowing",
    "petalos": "petals, cherry blossoms, wind",
    "brisa": "wind, flying hair, fluttering clothes",
    "gotas de sudor": "sweat drops",
    "mojado": "wet, water droplets",
}

DICCIONARIO_CAMARA_ES = {
    "plano contrapicado": "from below, low angle, dynamic angle",
    "desde muy abajo": "from below, low angle, dynamic angle",
    "plano picado": "from above, high angle",
    "primerisimo primer plano": "extreme close-up, face focus",
    "plano holandes": "dutch angle",
    "camara inclinada": "dutch angle",
    "ojo de pez": "fisheye",
    "profundidad de campo": "depth of field, bokeh",
    "fondo desenfocado": "depth of field, bokeh",
    "gran angular": "wide shot, wide angle",
    "vista de pajaro": "bird's eye view, from above",
    "plano detalle": "close-up, macro focus",
    "perfil": "profile, side view",
}

DICCIONARIO_LUZ_ATMOSFERA_ES = {
    "luz de ventana": "sunlight, window shadow, dappled sunlight",
    "luz de vela": "candlelight, dim lighting, warm light",
    "luz calida tenue": "candlelight, dim lighting, warm light",
    "luz de luna": "moonlight, night, blue lighting",
    "luz dramatica": "dramatic lighting, chiaroscuro, high contrast",
    "contraluz fuerte": "backlighting, rim light, lens flare",
    "atardecer dorado": "sunset, golden hour, orange sky",
    "ambiente oscuro": "dark, moody lighting, deep shadows",
    "luz de neon": "neon lights, colorful lighting, night",
    "hora azul": "twilight, blue hour, soft ambient light",
    "rayos de sol": "god rays, crepuscular rays, sunlight",
    "luz suave": "soft lighting, diffused light",
}

DICCIONARIO_SINONIMOS_ES = {
    "mira a la camara": "mirando a camara",
    "viendo a la camara": "mirando a camara",
    "sonriendo": "sonrisa",
    "cabello largo": "pelo largo",
    "cabello corto": "pelo corto",
    "de noche": "noche",
    "de dia": "dia",
    "fondo borroso": "fondo desenfocado",
    "toma cercana": "primer plano",
    "toma abierta": "plano general",
    "desde el suelo": "plano contrapicado",
    "luz de atardecer": "atardecer dorado",
    "poca luz": "ambiente oscuro",
    "chica": "",
}

DICCIONARIO_CALIDAD_NEGATIVA_ES = {
    "sin fondo": "detailed background, cluttered background",
    "sin texto": "text, watermark, signature, speech bubble",
    "estilo limpio": "messy lines, sketch, rough draft",
    "sin censura de barra": "mosaic censoring, bar censor",
}

# Claves canónicas NSFW -> tags en inglés (sin duplicados).
DICCIONARIO_NSFW_ES_BASE = {
    "desnuda": "completely nude, full frontal, uncensored, detailed swollen dripping cunt, engorged clit, rock hard nipples, gaping exposed asshole, raw vulnerable body, stripped of dignity",
    "desnudo": "completely nude, full frontal, uncensored, massive veiny throbbing cock, heavy cum-filled balls, thick precum leaking, dominant and threatening nude",
    "sin ropa": "stripped completely naked, no clothes left, fully exposed raw body, uncensored, helpless and exposed",
    "completamente desnuda": "completely nude, full frontal, uncensored, legs forced wide, gaping dripping pussy, visible cervix, hard nipples, ruined exposed anus, completely vulnerable",
    "semidesnuda": "clothes violently ripped off, topless and bottomless, tits out, panties destroyed and pushed aside, body marked and exposed",
    "pechos descubiertos": "topless, heavy hanging tits fully exposed, huge erect nipples, dark swollen areolae, tits grabbed and deformed roughly",
    "explicito": "extreme hardcore nsfw, graphic uncensored, brutal explicit sex, detailed destroyed genitals, filthy wet mess, dark and raw",
    "porno": "hardcore extreme porn, brutal fucking, uncensored graphic, rough penetration, cum-drenched, dark degenerate",
    "trasero": "massive fat jiggling ass, extreme ass focus, heavy buttocks spread open, detailed gaping asshole, red and spanked raw, presented for use",
    "culo": "enormous fat ass, brutal ass focus, cheeks forced apart, gaping ruined asshole, detailed anus, asshole completely wrecked and used",
    "muslos": "thick soft plush thighs, thigh focus, thighs forced open, wet and trembling, handprints and marks all over, shaking in fear",
    "entrepierna": "detailed destroyed pussy, gaping cunt stretched wide, juices pouring out, swollen clit, pussy focus, used and ruined hole, sore and abused",
    "pezones duros": "rock hard long nipples, hugely swollen puffy nipples, dark areolae, glistening, nipples twisted and abused painfully",
    "rubor intenso": "total mind break ahegao, eyes rolled completely back, tongue hanging long and drooling thick saliva, fucked stupid, tears streaming, broken empty expression",
    "pechos pequenos": "small perky tits, tiny breasts, petite chest, small nipples, flat chested, fragile and exposed",
    "pechos medianos": "medium sized breasts, natural tits, soft round breasts, average breasts, vulnerable cleavage",
    "pechos enormes": "gigantic hyper breasts, massive heavy tits, huge hanging udders, extreme breast focus, tits bigger than head, overwhelming",
    "pechos caidos": "heavy sagging tits, pendulous breasts, long hanging breasts, natural sag, heavy and used",
    "pechos firmes": "firm perky tits, gravity-defying breasts, tight round breasts, no sag, tense and sensitive",
    "pechos asimetricos": "uneven breasts, asymmetrical tits, one breast larger, natural imperfect and exposed",
    "lenceria": "destroyed slutty lingerie, sheer ripped lace, crotchless and nippleless, straps cutting deep into flesh, ruined and humiliating",
    "ropa interior": "tiny soaked ruined panties, micro thong yanked deep, bra torn apart, wet and filthy, barely hanging on in defeat",
    "escote pronunciado": "extreme forced cleavage, tits crushed together, heavy paizuri ready, breasts spilling out violently, exposed and used",
    "transparencia": "fully transparent wet fabric, nothing left to imagination, nipples and pussy completely visible, lewd and shameful outline",
    "ropa mojada pegada": "clothes completely soaked and glued to every curve, totally see-through, hard nipples piercing fabric, deep filthy cameltoe, cold and exposed",
    "tangas": "tiny micro thong buried in cunt, string cutting into flesh, ass completely exposed, thong soaked and ruined",
    "medias de red": "violently ripped fishnets, torn open pantyhose, holes everywhere, fishnet digging painfully into skin",
    "arneses": "brutal tight bondage harness, straps cutting deep into skin, heavy collar and leash, full restraints, completely helpless and owned",
    "pose sexual": "extreme sexual pose, explicit presenting, legs spread wide, holes exposed, ready to be used against her will",
    "misionario": "missionary position, legs forced up and open, deep penetration view, face to face, body pinned down and trapped",
    "doggy": "extreme doggy style, ass up high, face down, back arched hard, holes fully presented, face pressed to the floor",
    "cowgirl": "cowgirl position, riding hard, tits bouncing violently, looking down, forced to move while being used",
    "reverse cowgirl": "reverse cowgirl, ass focused, looking back in fear, deep penetration from behind while riding",
    "full nelson": "full nelson position, legs forced up and open, arms locked, completely restrained and exposed, no escape",
    "piledriver": "piledriver position, folded in half, ass up, deep brutal angle, body folded and completely controlled",
    "standing doggy": "standing doggy style, bent over, ass presented, legs shaking, being taken from behind while standing weakly",
    "legs over shoulders": "legs over shoulders, folded deep, maximum penetration, body completely open and vulnerable",
    "prone bone": "prone bone, lying flat face down, ass up slightly, deep grinding penetration, body pinned and helpless",
    "mating press": "mating press, legs pinned back, deep breeding position, body folded and dominated without mercy",
    "amazon position": "amazon position, woman on top but still dominated, pinning down, aggressive and overwhelming",
    "spooning": "spooning sex, body pressed tight from behind, deep intimate penetration, trapped in embrace",
    "bridge position": "bridge position, hips raised high, back arched extreme, deep access, body strained",
    "folding chair": "folded in half, knees to chest, maximum depth, body completely compressed and trapped",
    "suspended": "suspended in air, legs held up, body hanging, completely controlled and used with no support",
    "forcejeo": "desperate struggling, resisting in panic, thrashing body, trying to escape, arms and legs fighting uselessly",
    "forcejeando": "actively struggling in fear, body twisting, pushing away weakly, resisting while breaking",
    "resistiendo": "resisting with fading strength, fighting back, trying to close legs, arms pushing in vain",
    "lucha": "desperate physical struggle, wrestling against stronger force, body fighting while being overpowered",
    "intentando escapar": "trying to escape in panic, crawling away weakly, reaching for freedom that doesn't exist",
    "forcejeo inutil": "completely useless struggling, weak resistance, body already giving up, futile thrashing in despair",
    "forcejeo mientras la penetran": "struggling while being fucked, body fighting against the penetration in panic, desperate squirming",
    "forcejeo con lagrimas": "struggling while crying, tears and resistance mixed, sobbing and fighting at the same time, breaking",
    "intimidacion": "cold intense intimidation, dominant threatening presence, pure fear in eyes, absolute power imbalance",
    "intimidando": "actively intimidating, looming over like a predator, aggressive body language, forcing submission through terror",
    "amenazante": "deeply threatening expression, dark dominant stare, dangerous cold aura, pure fear-inducing presence",
    "miedo": "genuine deep fear expression, wide terrified eyes, trembling uncontrollably, scared and broken",
    "sometida por miedo": "submitting purely from fear, frozen in terror, complying out of pure dread, completely broken by intimidation",
    "mirada intimidante": "cold empty dominant stare, threatening predatory eyes, gaze that freezes, pure intimidation",
    "intimidacion verbal": "cruel verbal intimidation, cold aggressive talking down, threatening words that break the mind",
    "intimidacion fisica": "physical intimidation, grabbing with crushing force, looming body, size difference used as pure threat",
    "terror": "pure visceral terror, extreme fear, panicked wide eyes, body frozen in absolute dread",
    "fluidos": "excessive filthy fluids, body covered in wetness, shiny and disgusting, dripping everywhere",
    "lubricacion": "heavy forced lubrication, pussy juice pouring from abuse, excessive wetness, soaked in fear",
    "saliva": "thick saliva and drool, hanging strings, spit covered face, messy and degrading",
    "sudor": "heavy cold sweat, body covered in fear-sweat, glistening skin, sweaty and trembling",
    "squirt": "violent involuntary squirting, female ejaculation from overstimulation, liquid spraying, soaked and ashamed",
    "leche": "thick milk, lactating under stress, milk dripping from nipples, milky and exposed",
    "precum": "thick precum leaking, sticky precum strings, cock dripping with intent",
    "flujo": "heavy vaginal discharge mixed with fear, creamy fluids, messy juices running down trembling thighs",
    "humillacion": "deep psychological humiliation, degrading treatment, completely broken pride, reduced to an object",
    "degradacion": "total cold degradation, treated like trash, worthless empty expression, completely debased and discarded",
    "insultos": "cruel insults, heavy verbal degradation, called the worst names, psychological destruction",
    "usada": "used like a disposable toy, fully objectified, treated as nothing but holes, discarded body",
    "sucia": "filthy and disgusting, covered in mess, ruined and unclean, left in a shameful state",
    "publica": "public humiliation, exposed in front of others, deep shameful display, watched while completely broken",
    "escritos en el cuerpo": "cruel body writing, degrading words carved or written on skin, marked as property, permanent humiliation",
    "ahegao": "broken ahegao, eyes rolled back, tongue out long, drooling, fucked beyond reason, empty pleasure",
    "cara rota": "completely shattered face, deep mind break expression, empty dead eyes, destroyed by pleasure and pain",
    "orgasmo facial": "overwhelming orgasm face, convulsing in despair, eyes unfocused, mouth open in silent broken scream",
    "cara de dolor": "raw pain face, gritted teeth, eyes squeezed shut with tears, suffering mixed with forced pleasure",
    "cara de placer": "overwhelmed unwilling pleasure face, lost in unwanted ecstasy, moaning in defeat",
    "mirada vacia": "completely empty vacant stare, mind fully broken, no thoughts left, hollow and gone",
    "lengua afuera": "tongue hanging out limply, long drooling tongue, ahegao of total surrender, saliva dripping endlessly",
    "gangbang": "brutal dark gangbang, multiple men, completely surrounded, used by many without mercy, holes filled, identity erased",
    "trio": "dark threesome, two cocks, double overwhelming attention, spit roasted, completely outnumbered",
    "spitroast": "cruel spitroast, cock in mouth and pussy at the same time, used from both ends, no escape",
    "doble penetracion": "painful double penetration, both holes filled at once, extreme stretching, body overloaded",
    "triple penetracion": "brutal triple penetration, all holes filled, completely stuffed beyond limit, total overload",
    "bukkake": "heavy degrading bukkake, multiple cumshots on face and body, covered until unrecognizable, erased by cum",
    "train": "passed around coldly, used one after another without pause, continuous fucking, no rest or mercy",
    "juguetes": "cruel sex toys, inserted objects, mechanical relentless stimulation, toy used as weapon",
    "dildo": "large thick dildo, extreme stretching, deep painful insertion, toy fucking without care",
    "vibrador": "powerful overstimulating vibrator, intense cruel vibration, forced endless orgasm, broken by pleasure",
    "plug anal": "thick painful anal plug, stretched asshole, plug buried deep, constant reminder of ownership",
    "fisting": "brutal fisting, hand buried deep, extreme tearing stretch, fist fucking, hole destroyed",
    "maquina sexual": "relentless fucking machine, mechanical merciless pounding, endless thrusting, machine-broken",
    "marcas": "dark body marks, deep bruises, handprints, scratches, permanent evidence of use and ownership",
    "moretones": "dark purple bruises, impact marks, body covered in evidence of violence",
    "chupetones": "dark possessive hickeys, deep love bites, neck and body marked as claimed",
    "aranazos": "deep scratches, nail marks, red painful lines, clawed in struggle or possession",
    "huellas de manos": "deep red handprints, grip marks on ass and tits, evidence of hard grabbing",
    "cuerda marks": "deep rope marks, painful indentations from bondage, red lines that linger",
    "dominante": "cold extreme dominant, absolute control, aggressive and detached, taking everything",
    "sumisa": "completely broken submissive, will destroyed, obedient from fear, accepting everything in silence",
    "amo": "cruel master, absolute owner, total cold control, treating as pure property",
    "esclava": "broken slave, owned body, no rights left, complete submission, reduced to property",
    "depredador": "cold predator, hunting, dangerous and patient, taking by force without emotion",
    "usada y tirada": "used and discarded like trash, lying ruined on the floor, cum leaking, completely exhausted and broken",
    "despues del sexo": "after being used, messy and destroyed, cum covered, holes gaping, completely spent and empty",
    "agujeros abiertos": "painfully gaping holes, used open, slow to close, ruined and exposed",
    "temblando": "body trembling uncontrollably, aftershocks of fear and overstimulation, unable to stop shaking",
    "inconsciente": "fucked unconscious, passed out from intensity and trauma, limp used body, completely gone",
    "pose provocativa": "forced presenting pose, back arched hard, ass up high, face down, legs forced wide open, broken and offering",
    "a cuatro patas": "on all fours in defeat, extreme doggy, ass raised high, face down on the floor, both holes presented for destruction",
    "mirada seductora": "broken empty stare, half-dead eyes, lip bitten raw, pure defeated lust mixed with fear",
    "masturbacion": "forced violent masturbation, fingers buried deep and rough, pussy squirting from abuse, clit punished, orgasm face shattered",
    "sexo": "brutal dark fucking, deep hard pounding, rough vaginal destruction, body shaking in pain and forced pleasure, wet filthy sounds",
    "sexo oral": "brutal throat fucking, extreme deepthroat, massive throat bulge, messy spit and tears, eyes rolled back, choking in fear",
    "sexo anal": "brutal anal destruction, deep violent anal pounding, gaping ruined asshole, ass focus, overflowing anal creampie, hole completely wrecked",
    "corrida": "massive cold cumshot, thick ropes of cum everywhere, face completely covered, cum on tits and ass, heavy degrading bukkake",
    "creampie": "heavy overflowing creampie, cum pumped deep and forced out, thick cum pouring from used hole, creampie of ownership",
    "manoseo": "violent possessive groping, tits squeezed and deformed hard, ass grabbed and spread with force, fingers digging deep",
    "bdsm": "extreme dark bondage, rope cutting into skin, tight ball gag, heavy collar and leash, total cold domination, pain without comfort",
    "llorando": "crying in despair, tears streaming down face, heavy sobbing, mascara ruined, broken crying from pain and defeat",
    "llanto": "heavy hopeless sobbing, uncontrollable crying, tears pouring without end, face wet with despair",
    "lagrimas": "thick tears of defeat streaming, tears running down cheeks, watery broken eyes, tears dripping onto used body",
    "ojos llorosos": "watery bloodshot eyes full of fear, tears welling constantly, crying eyes that have given up",
    "llorando de placer": "crying from unwanted overwhelming pleasure, tears of broken ecstasy, sobbing while cumming against her will",
    "llorando de dolor": "crying from raw pain, tears of agony, sobbing while being destroyed, pain with no relief",
    "llorando sin parar": "uncontrollable continuous crying, endless tears of despair, sobbing non-stop, face completely soaked in broken tears",
    "cara llorosa": "tear-stained defeated face, wet crying face, mascara completely ruined, pure despair expression",
}

# Jerga y adverbios en -mente -> clave canónica en DICCIONARIO_NSFW_ES_BASE.
DICCIONARIO_NSFW_ALIAS_ES = {
    "en bolas": "desnuda",
    "en pelotas": "desnuda",
    "encuerada": "desnuda",
    "encuerado": "desnudo",
    "sin nada encima": "sin ropa",
    "en cueros": "completamente desnuda",
    "a medio vestir": "semidesnuda",
    "tetas al aire": "pechos descubiertos",
    "bien explicito": "explicito",
    "a full nsfw": "porno",
    "nalgas": "trasero",
    "pompis": "trasero",
    "ortito": "culo",
    "ano": "culo",
    "piernas gruesas": "muslos",
    "concha": "entrepierna",
    "chocha": "entrepierna",
    "tetillas duras": "pezones duros",
    "cara roja": "rubor intenso",
    "chichis chicas": "pechos pequenos",
    "tetitas": "pechos pequenos",
    "tetas normales": "pechos medianos",
    "tetazas": "pechos enormes",
    "ubres": "pechos enormes",
    "tetas caidas": "pechos caidos",
    "tetas paradas": "pechos firmes",
    "tetas disparejas": "pechos asimetricos",
    "ropa sexy": "lenceria",
    "calzones": "ropa interior",
    "escotazo": "escote pronunciado",
    "transparencias": "transparencia",
    "ropa pegada": "ropa mojada pegada",
    "hilo dental": "tangas",
    "malla rota": "medias de red",
    "correas": "arneses",
    "pose hot": "pose sexual",
    "de frente": "misionario",
    "en perrito": "doggy",
    "arriba": "cowgirl",
    "de espaldas montando": "reverse cowgirl",
    "llave": "full nelson",
    "doblada": "piledriver",
    "parada de perrito": "standing doggy",
    "piernas al hombro": "legs over shoulders",
    "boca abajo": "prone bone",
    "aplastada": "mating press",
    "dominando arriba": "amazon position",
    "de cucharita": "spooning",
    "en arco": "bridge position",
    "hecha bolita": "folding chair",
    "colgando": "suspended",
    "forcejeos": "forcejeo",
    "zafandose": "forcejeando",
    "poniendo resistencia": "resistiendo",
    "peleando": "lucha",
    "huyendo": "intentando escapar",
    "sin fuerzas": "forcejeo inutil",
    "forcejeo duro": "forcejeo mientras la penetran",
    "llorando y luchando": "forcejeo con lagrimas",
    "presion": "intimidacion",
    "apretando": "intimidando",
    "que da miedo": "amenazante",
    "panico": "miedo",
    "rendida por miedo": "sometida por miedo",
    "mirada pesada": "mirada intimidante",
    "gritos": "intimidacion verbal",
    "encima": "intimidacion fisica",
    "terror puro": "terror",
    "liquidos": "fluidos",
    "mojada a chorros": "lubricacion",
    "babas": "saliva",
    "chivo": "sudor",
    "chorros": "squirt",
    "leche materna": "leche",
    "liquido previo": "precum",
    "descarga": "flujo",
    "verguenza": "humillacion",
    "rebajada": "degradacion",
    "puteadas": "insultos",
    "gastada": "usada",
    "cochina": "sucia",
    "a la vista": "publica",
    "rayones en la piel": "escritos en el cuerpo",
    "ojos en blanco": "ahegao",
    "destrozada": "cara rota",
    "cara de venida": "orgasmo facial",
    "sufriendo": "cara de dolor",
    "caliente perdida": "cara de placer",
    "ida": "mirada vacia",
    "babeando": "lengua afuera",
    "entre varios": "gangbang",
    "de a tres": "trio",
    "doble boca": "spitroast",
    "dos a la vez": "doble penetracion",
    "tres a la vez": "triple penetracion",
    "banada en leche": "bukkake",
    "fila": "train",
    "consoladores": "juguetes",
    "palo": "dildo",
    "bala": "vibrador",
    "tapon": "plug anal",
    "mano adentro": "fisting",
    "maquina": "maquina sexual",
    "golpes": "marcas",
    "morados": "moretones",
    "chupetes": "chupetones",
    "rasgunos": "aranazos",
    "manotazos": "huellas de manos",
    "marcas de soga": "cuerda marks",
    "manda": "dominante",
    "obediente": "sumisa",
    "dueno": "amo",
    "sirvienta": "esclava",
    "cazador": "depredador",
    "tirada": "usada y tirada",
    "acabada": "despues del sexo",
    "abierta": "agujeros abiertos",
    "tiritando": "temblando",
    "noqueada": "inconsciente",
    "provocando": "pose provocativa",
    "en cuatro": "a cuatro patas",
    "mirada hot": "mirada seductora",
    "tocandose": "masturbacion",
    "coger": "sexo",
    "mamada": "sexo oral",
    "anal": "sexo anal",
    "venida": "corrida",
    "relleno": "creampie",
    "manoseos": "manoseo",
    "atada": "bdsm",
    "lloriqueando": "llorando",
    "sollozos": "llanto",
    "lagrimones": "lagrimas",
    "ojos rojos": "ojos llorosos",
    "llorando rico": "llorando de placer",
    "llorando feo": "llorando de dolor",
    "a moco tendido": "llorando sin parar",
    "cara mojada": "cara llorosa",
    "desnudamente": "desnuda",
    "abiertamente": "completamente desnuda",
    "crudamente": "explicito",
    "obscuramente": "porno",
    "sensualmente": "mirada seductora",
    "ruborizadamente": "rubor intenso",
    "provocativamente": "pose provocativa",
    "transparentemente": "transparencia",
    "profundamente": "mating press",
    "agresivamente": "amazon position",
    "desesperadamente": "forcejeo",
    "resistidamente": "resistiendo",
    "furiosamente": "lucha",
    "inutilmente": "forcejeo inutil",
    "amenazadoramente": "amenazante",
    "temerosamente": "miedo",
    "aterrorizadamente": "terror",
    "friamente": "intimidacion",
    "abundantemente": "fluidos",
    "copiosamente": "creampie",
    "humillantemente": "humillacion",
    "degradantemente": "degradacion",
    "cruelmente": "insultos",
    "vergonzosamente": "publica",
    "dolorosamente": "cara de dolor",
    "placenteramente": "cara de placer",
    "vaciamente": "mirada vacia",
    "salvajemente": "sexo",
    "brutalmente": "sexo",
    "violentamente": "manoseo",
    "ansiosamente": "rubor intenso",
    "continuamente": "train",
    "dominantemente": "dominante",
    "sumisamente": "sumisa",
    "exhaustivamente": "usada y tirada",
    "temblorosamente": "temblando",
    "inconscientemente": "inconsciente",
    "desconsoladamente": "llorando sin parar",
    "amargamente": "llorando de dolor",
}

DICCIONARIO_NSFW_ES_COMPLETO = {
    **DICCIONARIO_NSFW_ES_BASE,
    **DICCIONARIO_NSFW_ALIAS_ES,
}
DICCIONARIO_NSFW_ES = DICCIONARIO_NSFW_ES_COMPLETO

_CAMARA_IDX = _normalizar_claves_dict(DICCIONARIO_CAMARA_ES)
_LUZ_IDX = _normalizar_claves_dict(DICCIONARIO_LUZ_ATMOSFERA_ES)
_SINONIMOS_IDX = _normalizar_claves_dict(DICCIONARIO_SINONIMOS_ES)
_NEGATIVOS_IDX = _normalizar_claves_dict(DICCIONARIO_CALIDAD_NEGATIVA_ES)

_SFW_IDX = {
    **_normalizar_claves_dict(DICCIONARIO_SFW_ES),
    **_CAMARA_IDX,
    **_LUZ_IDX,
}
_NSFW_IDX = _resolver_cadenas_internas(DICCIONARIO_NSFW_ES_COMPLETO)
DICCIONARIO_ANIME_ES = {**_SFW_IDX, **_NSFW_IDX}


def _construir_patron(diccionario):
    claves = sorted(diccionario.keys(), key=len, reverse=True)
    return re.compile(
        r"(?<!\w)(?:" + "|".join(re.escape(k) for k in claves) + r")(?!\w)"
    )


_PATRON_SINONIMOS = _construir_patron(_SINONIMOS_IDX)
_PATRON_NEGATIVOS = _construir_patron(_NEGATIVOS_IDX)


def _diccionario_para_modo(modo_contenido):
    modo = (modo_contenido or "sfw").strip().lower()
    if modo == "nsfw":
        return "nsfw", DICCIONARIO_ANIME_ES
    return "sfw", _SFW_IDX


def obtener_diccionario_efectivo(modo_contenido="sfw"):
    return _diccionario_para_modo(modo_contenido)


def _patron_para_modo(modo, diccionario):
    firma = (modo, len(diccionario), tuple(sorted(diccionario.keys())))
    if firma not in _PATRONES_CACHE:
        _PATRONES_CACHE.clear()
        _PATRONES_CACHE[firma] = _construir_patron(diccionario)
    return _PATRONES_CACHE[firma]


def _preprocesar_sinonimos_y_negativos(texto_norm):
    negativos_detectados = []

    def _capturar_neg(match):
        clave = match.group(0)
        negativos_detectados.extend(
            t.strip() for t in _NEGATIVOS_IDX[clave].split(",") if t.strip()
        )
        return " "

    sin_neg = _PATRON_NEGATIVOS.sub(_capturar_neg, texto_norm)
    con_sin = _PATRON_SINONIMOS.sub(
        lambda m: f" {_SINONIMOS_IDX[m.group(0)]} ", sin_neg
    )
    return _RE_ESPACIOS.sub(" ", con_sin).strip(" ,."), negativos_detectados


def _cargar_traductor_cpu(model_id="Helsinki-NLP/opus-mt-es-en"):
    global _TRADUCTOR_CPU, _TOKENIZER_CPU
    if _TRADUCTOR_CPU is not None and _TOKENIZER_CPU is not None:
        return _TOKENIZER_CPU, _TRADUCTOR_CPU
    try:
        from transformers import MarianMTModel, MarianTokenizer

        tokenizer = MarianTokenizer.from_pretrained(model_id)
        model = MarianMTModel.from_pretrained(model_id)
        model.to("cpu")
        model.eval()
        _TOKENIZER_CPU = tokenizer
        _TRADUCTOR_CPU = model
        return _TOKENIZER_CPU, _TRADUCTOR_CPU
    except Exception:
        return None, None


@lru_cache(maxsize=256)
def _traducir_marian_cached(texto_es_input, model_id="Helsinki-NLP/opus-mt-es-en"):
    tokenizer, model = _cargar_traductor_cpu(model_id=model_id)
    if tokenizer is None or model is None:
        return None
    with torch.inference_mode():
        tokens = tokenizer(
            [texto_es_input], return_tensors="pt", padding=True, truncation=True
        )
        trad = model.generate(**tokens, max_new_tokens=96)
        return tokenizer.decode(trad[0], skip_special_tokens=True)


def _frase_a_tags_en(frase_en):
    tags = []
    for parte in _RE_PARTES_EN.split(frase_en):
        palabras = [
            tok.strip("'-")
            for tok in _RE_TOKENS_EN.findall(parte.lower())
            if tok.strip("'-") and tok.strip("'-") not in _STOPWORDS_EN
        ]
        if not palabras:
            continue
        if len(palabras) <= 3:
            tags.append(" ".join(palabras))
        else:
            for i in range(0, len(palabras), 2):
                chunk = " ".join(palabras[i : i + 2])
                if chunk:
                    tags.append(chunk)
    return tags


def _aplicar_filtro_seguro(texto, filtrar_estilo, filtrar_seguridad):
    try:
        return filtrar_prompt_seguro(
            texto,
            filtrar_estilo=filtrar_estilo,
            filtrar_seguridad=filtrar_seguridad,
        )
    except TypeError:
        return filtrar_prompt_seguro(texto)


def traducir_idea_a_tags_detalle(
    texto_es,
    usar_modelo_cpu=False,
    max_tags=32,
    filtrar_estilo=False,
    filtrar_seguridad=False,
    modo_contenido="sfw",
):
    original_limpio = _RE_ESPACIOS.sub(" ", (texto_es or "").strip())
    limpio = _normalizar_texto(original_limpio)
    if not limpio:
        return {
            "tags": "",
            "origen": "vacio",
            "bloqueados": [],
            "sin_traducir": "",
            "negativos_extra": "",
        }

    limpio, negativos_extra = _preprocesar_sinonimos_y_negativos(limpio)
    modo_norm, diccionario = _diccionario_para_modo(modo_contenido)
    patron = _patron_para_modo(modo_norm, diccionario)

    tags_detectados = []
    coincidencias = 0

    def _reemplazar_match(match):
        nonlocal coincidencias
        coincidencias += 1
        clave = match.group(0)
        en_tags = diccionario[clave]
        tags_detectados.extend(t.strip() for t in en_tags.split(",") if t.strip())
        return " "

    restante_crudo = patron.sub(_reemplazar_match, limpio)
    sin_traducir = _limpiar_restante_es(restante_crudo)

    if not sin_traducir:
        origen = f"diccionario_{modo_norm}"
    elif usar_modelo_cpu:
        try:
            texto_en = _traducir_marian_cached(sin_traducir)
            if texto_en:
                tags_detectados.extend(_frase_a_tags_en(texto_en))
                origen = (
                    f"marian_cpu+diccionario_{modo_norm}"
                    if coincidencias
                    else f"marian_cpu_{modo_norm}"
                )
            else:
                origen = f"diccionario_{modo_norm}_sin_marian"
        except Exception:
            origen = f"diccionario_{modo_norm}_fallback"
    else:
        origen = (
            f"diccionario_{modo_norm}_parcial"
            if coincidencias
            else f"sin_traducir_es_{modo_norm}"
        )

    vistos = set()
    candidatos = []
    for tag in tags_detectados:
        t = _RE_ESPACIOS.sub(" ", tag).strip().lower()
        if not t or t in vistos:
            continue
        vistos.add(t)
        candidatos.append(t)
        if len(candidatos) >= max_tags:
            break

    tags_finales, bloqueados = _aplicar_filtro_seguro(
        ", ".join(candidatos),
        filtrar_estilo=filtrar_estilo,
        filtrar_seguridad=filtrar_seguridad,
    )
    return {
        "tags": tags_finales,
        "origen": origen,
        "bloqueados": bloqueados,
        "sin_traducir": sin_traducir,
        "negativos_extra": ", ".join(dict.fromkeys(negativos_extra)),
    }


def traducir_idea_a_tags(
    texto_es,
    usar_modelo_cpu=False,
    max_tags=32,
    filtrar_estilo=False,
    filtrar_seguridad=False,
    modo_contenido="sfw",
):
    res = traducir_idea_a_tags_detalle(
        texto_es=texto_es,
        usar_modelo_cpu=usar_modelo_cpu,
        max_tags=max_tags,
        filtrar_estilo=filtrar_estilo,
        filtrar_seguridad=filtrar_seguridad,
        modo_contenido=modo_contenido,
    )
    return res["tags"], res["origen"], res["bloqueados"]
