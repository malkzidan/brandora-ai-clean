"""Render public business evidence literally, never infer policies or perform actions."""
import re
from ..layer1 import split_greeting
from ..nlu import normalize, with_lam


def missing_business_answer(language):
    return ("معنديش معلومة مؤكدة عن ده دلوقتي." if language == "ar"
            else "I don't have confirmed information about that right now.")


def unread_business_answer(language):
    """The shop's record was not read. Nothing is known about it either way, so this says only that.

    Distinct from missing_business_answer on purpose: "nothing is recorded" is a claim about her shop, and a read
    that came back INVALID (or did not land at all) read nothing, so it cannot support that claim.
    """
    return ("مش قادر أتأكد من السجل دلوقتي. هسأل صاحب المحل وأرد عليك." if language == "ar"
            else "I can't check the shop's record right now. I'll ask the owner and get back to you.")


_TOPICS = {key: re.compile(r"(?<!\w)(?:" + pattern + r")(?!\w)") for key, pattern in {
    "shipment_inspection": r"(?:افتح|فتح|اشوف|معاينه) الشحنه|open (?:the )?(?:parcel|package|shipment)",
    "warranty": r"(?:ال)?ضمان|warrant(?:y|ies)|guarantee",
    "social": r"انست[اج]?جرام|انستغرام|فيس ?بوك|instagram|facebook|social media",
    "pickup": r"(?:ال)?استلام من الفرع|(?:استلم|استلمه|استلمها) من الفرع|تسليم باليد|pick ?up|collection from",
    "exchange": r"(?:ال)?استبدال|(?:ال)?تبديل|exchanges?|exchange (?:it|the)|استبدل(?:ه|ها|ها)?|ابدل(?:ه|ها)?",
    "returns": r"returns?|refunds?|exchanges?|(?:ال)?(?:استبدال|استرجاع|ترجيع|مرتجعات?)|ارجع المنتج|ارجع(?:ه|ها)?|ارجّع|أرجّع|نرجع(?!\s*ل)|ترجع|استبدل|ابدل|بستبدل",
    "payment": r"payments?|pay|(?:ال)?الدفع|دفع|ادفع|ندفع|بدفع|تدفع|كاش|انستا ?باي|فودافون|insta ?pay|vodafone cash|cash(?: on delivery)?",
    "delivery": r"(?:ال)?(?:توصيل|شحن)|بتوصل\w*|بتشحن\w*|توصل (?:يوم |ال)?\w+|ه?يوصل(?:ني|ك|نا|ها|ه)?|delivery|deliver|shipping|ابعتها (?:على|ل|الى|إلى)|ابعته (?:على|ل|الى|إلى)|ابعتهالي|شحنها (?:ل|على)|الشحن (?:على|ل)",
    "holidays": r"(?:ال)?(?:اجاز[ةه]|أجاز[ةه]|عطل[ةه]|عيد|اعياد|أعياد|اجازات|أجازات)|holiday|vacation|public holiday",
    "hours": r"opening hours|working hours|business hours|(?:when|what time) do you (?:open|close)|(?:ال)?مواعيد\w*|"
             r"بتفتح\w*|بتقفل\w*|ساعات (?:العمل|الشغل)|(?:ال)?(?:محل|متجر|فرع)?\s*(?:فاتح|مفتوح|مفتوحين|شغالين)|"
             r"(?:امتى|امتي) (?:تفتحوا|تقفلوا|بتفتحوا|بتقفلوا)|(?:تفتحوا|تقفلوا) (?:امتى|امتي)|"
             r"(?:تفتحوا|تقفلوا|بتفتحوا|بتقفلوا|فاتحين|مفتوحين|شغالين)|(?:are you )?open (?:now|today)|"
             r"فاتح(?:ين|ه|ة)? (?:دلوقتي|دلوقت|النهارده|النهاردة)",
    "address": r"^(?:ال)?عنوان(?: ايه| فين)?$|عنوان(?:كم|كو)|(?:ال)?فرع(?:كم|كو)?|(?:فين|مكان) المحل|انتو?ا? فين|(?:store|shop|your) address|where are you(?: located)?|branches?",
    "phone": r"رقم (?:التليفون|التلفون|الهاتف|المحل|صاحب المحل|التواصل)|تليفونكم|phone(?: number)?|telephone|contact (?:info|details|number)",
    "description": r"(?:نبذه|وصف) عن المتجر|about your (?:shop|store|business)",
    "name": r"(?:business|store|shop|brand) name|اسم (?:المحل|المتجر+|البيزنس|البراند|البرند)|انتو?ا? اسمكم|(?:المحل|المتجر|البراند) اسمه",
    # Status of an order she already placed, never a request to place one: "اطلب" is not a match here.
    "order_status": r"(?:فين|وصل|وصلت|وصلني|حالة|حاله|رقم|تتبع|اتأكد من)\s*(?:ال)?(?:طلب|أوردر|اوردر)|"
                    r"(?:ال)?(?:طلب|أوردر|اوردر)\s*(?:رقم|نمرة|وصل|فين|امتى|إمتى)|"
                    r"(?:ال)?(?:طلب|أوردر|اوردر)(?:ي|ى|تي|تى)\s*(?:وصل|فين|امتى|إمتى|حالته|حالتي|رقمه)|"
                    r"order (?:status|number|tracking)|where(?:'s| is) my order|track (?:my )?order",
    "complaint": r"(?:ال)?(?:شكوى|شكوه)|أشكي|اشكي|مش عاجبني|مش عاجبني|تالف|مكسور|بايت|ناقص|"
                 r"اتأخر|متأخر|وصلني غلط|وصل غلط|complain|complaint|damaged|broken|wrong item|"
                 r"late|missing item",
    "wholesale": r"(?:ال)?(?:جملة|جمله)|wholesale|bulk (?:price|order)|سعر (?:ال)?جمل[ةه]|بالكمي[ةه]|كمي[ةه] كبير[ةه]",
    "website": r"(?:ال)?موقع|ويب ?سايت|website|لينك (?:الموقع|المتجر)|online store",
}.items()}
_STOP = set("what is the a an do you your are can how i of please هل ما هو هي في عندكم ممكن ايه إيه".split())


_PLACES = frozenset(normalize(word) for word in (
    "القاهرة القاهره الجيزة الجيزه الاسكندرية الاسكندريه اسكندرية اسكندريه المنصورة المنصوره طنطا اسيوط أسيوط "
    "الاقصر الأقصر اسوان أسوان بورسعيد السويس الاسماعيلية الإسماعيلية دمياط الزقازيق المنيا بني_سويف بنها "
    "شبرا مدينة_نصر المعادي المهندسين الزمالك مصر السعودية جدة الرياض دبي الكويت قطر الامارات الإمارات").split())


def _place_only(text: str) -> bool:
    """True for a message that is only a place ("للجيزة", "في اسكندرية"): a delivery question, not a product."""
    words = [word[1:] if word.startswith("و") and len(word) > 3 else word for word in normalize(text).split() if word]
    if not words or len(words) > 3:
        return False
    last = words[-1]
    if last in _PLACES:
        return True
    for prefix in ("لل", "بال", "كال", "فال", "ل", "ب", "في", "ف", "على", "الى"):
        if last.startswith(prefix) and len(last) - len(prefix) >= 3:
            # Only a known place, or a definite one ("بالجيزة" / "للجيزة"), is a place question: "بوهو"
            # is a product word that happens to start with ب.
            rest = last[len(prefix):]
            if rest in _PLACES or ("ال" + rest) in _PLACES or rest.startswith("ال") and rest[2:] in _PLACES:
                return True
    return False


_PLACE_WORD = re.compile(r"^(?:و|ف)?(?:ل|في|ب|على|الى)?(?:ال)?[\u0600-\u06FF]{3,12}$")

# Words that carry no request at all: acknowledgements, discourse markers, conjunctions and pronouns. A
# message made only of these is conversation, never a product she named.
_CONVERSATIONAL = frozenset(normalize(word) for word in (
    "خلاص اوكي اوكيه أوكي تمام طيب طب ماشي ماشى شكرا وشكرا تسلم تسلمي معلش حاضر يلا يالا لسه لسة الكل "
    "حاجة حاجه ايه إيه اها آها اه أيوة ايوه لا لأ لاء نعم ممكن بس كمان برضو برضه كذلك ده دي دا هو هي انا "
    "انت انتي حضرتك طبعا اكيد يارب طب تماما معليش اسف اسفة اسفه اوكي اوكيه ابعت ابعتها ابعته هات وريني "
    "ok okay fine thanks thank hi hello hey bye yes no sure please sorry cool great good alright yeah yep "
    "nope got it").split())


def conversational_only(text: str) -> bool:
    """True for a message that is only an acknowledgement or a discourse marker: "خلاص", "طب", "لسه"."""
    words = [word.strip("،,.!?؛") for word in normalize(text or "").split()]
    words = [word for word in words if word]
    return bool(words) and len(words) <= 3 and all(word in _CONVERSATIONAL for word in words)


def business_topics(question):
    _, text = split_greeting(question)
    topics = tuple(topic for topic, pattern in _TOPICS.items() if pattern.search(text))
    for specific in ("shipment_inspection", "pickup", "social"):
        if specific in topics:
            return (specific,)
    if "payment" in topics and re.search(r"cash on delivery|الدفع عند الاستلام", text):
        return tuple(topic for topic in topics if topic != "delivery")
    if "delivery" in topics and not re.search(r"بكام|رسوم|fee|cost|price", text):
        if re.search(r"محافظات|مناطق|governorates|delivery areas|ship to", text):
            return tuple("delivery_detail" if topic == "delivery" else topic for topic in topics)
        if re.search(r"كام يوم|مده|امتي|امتى|يوم |الخميس|الجمعه|السبت|الاحد|الاثنين|الثلاثاء|الاربعاء|how long|when|date", text):
            return tuple("delivery_detail" if topic == "delivery" else topic for topic in topics)
    return topics


_MISSING_AR = {
    "hours": "المواعيد مش مسجلة عندي للأسف. تحب أوصلك بصاحب المحل يأكدلك المواعيد؟",
    "address": "العنوان مش مسجل عندي. تحب أوصلك بصاحب المحل يديك العنوان بالظبط؟",
    "phone": "رقم التواصل مش مسجل عندي. أقدر أوصلك بصاحب المحل يرد عليك.",
    "payment": "طرق الدفع مش مسجلة عندي. تحب أسأل صاحب المحل يأكدلك المتاح؟",
    "delivery": "تفاصيل التوصيل مش مسجلة عندي. أقدر أوصلك بصاحب المحل يأكدلك الشحن والرسوم.",
    "delivery_detail": "تفاصيل التوصيل مش مسجلة عندي. تحب أوصلك بصاحب المحل يأكدلك المواعيد والمحافظات؟",
    "returns": "سياسة الاسترجاع مش مسجلة عندي. صاحب المحل هو اللي يقدر يوضحلك الشروط.",
    "exchange": "سياسة الاستبدال مش مسجلة عندي. صاحب المحل هو اللي يقدر يوضحلك الشروط.",
    "warranty": "الضمان مش مسجل عندي، ومش هأكدلك حاجة مش متسجلة. أوصلك بصاحب المحل؟",
    "social": "حسابات السوشيال مش مسجلة عندي، ومش هبعتلك لينك مش متأكد منه. تحب أوصلك بصاحب المحل؟",
    "pickup": "الاستلام من الفرع مش مسجل عندي. تحب أتأكدلك من صاحب المحل؟",
    "shipment_inspection": "فتح الشحنة قبل الدفع مش مسجل عندي. تحب أسأل صاحب المحل؟",
    "description": "الوصف مش مسجل عندي للأسف. تحب أوصلك بصاحب المحل؟",
    "order_status": "مش قادر أفتح حالة الطلبات من هنا، ومش هأكدلك حاجة مش مسجلة عندي. ابعتلي رقم الطلب "
                    "وأوصلك بصاحب المحل يتأكدلك منه.",
    "complaint": "متأسفين إن ده حصل. صاحب المحل هو اللي يقدر يحل الموضوع ده، وأوصلك بيه على طول.",
    "wholesale": "أسعار الجملة مش مسجلة عندي. تحب أوصلك بصاحب المحل يقولك التفاصيل؟",
    "website": "مفيش موقع مسجل عندي، ومش هبعتلك لينك مش متأكد منه. تحب أوصلك بصاحب المحل؟",
    "holidays": "مفيش عندي أجازات مسجلة، والمواعيد المسجلة هي مواعيد الأسبوع العادي. تحب أوصلك بصاحب المحل "
                "يأكدلك لو فيه أجازة؟",
}
_MISSING_EN = {
    "hours": "I don't have the opening hours saved. Want me to put you through to the shop owner?",
    "address": "I don't have the address saved. Want me to ask the shop owner for it?",
    "phone": "I don't have a contact number saved. I can put you through to the owner.",
    "payment": "Payment methods aren't saved here. Want me to check with the shop owner?",
    "delivery": "Delivery details aren't saved here. I can ask the owner about shipping and fees.",
    "delivery_detail": "Delivery details aren't saved here. Want me to check timings and areas with the owner?",
    "returns": "The return policy isn't saved here. Want me to ask the owner about the conditions?",
    "exchange": "The exchange policy isn't saved here. Want me to ask the owner about the conditions?",
    "warranty": "I don't have warranty information, and I won't confirm something that isn't recorded. Shall I ask the owner?",
    "social": "I don't have the shop's social accounts, and I won't send a link I can't verify. Want me to ask the owner?",
    "pickup": "Branch pickup isn't recorded here. Want me to confirm with the owner?",
    "shipment_inspection": "Opening the parcel before paying isn't recorded here. Shall I ask the owner?",
    "description": "There's no description saved for that. Want me to put you through to the owner?",
    "order_status": "I can't open order status from here, and I won't confirm something that isn't recorded. "
                    "Send me the order number and I'll put you through to the owner to check it.",
    "complaint": "Sorry that happened. The shop owner is the one who can sort this out, and I'll put you "
                 "through to them.",
    "wholesale": "Wholesale prices aren't saved here. Want me to ask the owner for the details?",
    "website": "There's no website saved here, and I won't send a link I can't verify. Want me to put you "
               "through to the owner?",
    "holidays": "I have no holidays recorded; the hours I have are the normal weekly ones. Want me to ask the "
                "owner whether there is a holiday?",
}


def missing_topic_answer(topic: str, language: str) -> str:
    """A specific, human 'we don't have that recorded' line per topic."""
    table = _MISSING_AR if language == "ar" else _MISSING_EN
    return table.get(topic) or missing_business_answer(language)


_DAYS = {
    "السبت": "SATURDAY", "الاحد": "SUNDAY", "الأحد": "SUNDAY", "الاتنين": "MONDAY", "الاثنين": "MONDAY",
    "الثلاثاء": "TUESDAY", "الاربع": "WEDNESDAY", "الأربع": "WEDNESDAY", "الاربعاء": "WEDNESDAY",
    "الأربعاء": "WEDNESDAY", "الخميس": "THURSDAY", "الجمعه": "FRIDAY", "الجمعة": "FRIDAY",
    "saturday": "SATURDAY", "sunday": "SUNDAY", "monday": "MONDAY", "tuesday": "TUESDAY",
    "wednesday": "WEDNESDAY", "thursday": "THURSDAY", "friday": "FRIDAY",
}


def _asked_day(text):
    """The weekday a working-hours question names, as a WorkingHour dayOfWeek value, or None."""
    spoken = normalize(text or "")
    for word, day in _DAYS.items():
        if re.search(r"(?<!\w)" + re.escape(normalize(word)) + r"(?!\w)", spoken):
            return day
    return None


_AREA_ASK = re.compile(r"(?:محافظات|مناطق|خارج|دولي|سعودي|السعوديه|جده|جدة|الرياض|دبي|الكويت|قطر|الامارات|الإمارات|"
                       r"governorates|areas|abroad|international|ship to|deliver to)", re.I)


_TOTAL_WITH_DELIVERY = re.compile(r"(?:الإجمالي|الاجمالي|total).{0,30}(?:توصيل|شحن|delivery)|"
                                  r"(?:توصيل|شحن|delivery).{0,30}(?:الإجمالي|الاجمالي|total)", re.I)


def store_now():
    """The store's own clock. Hours rows carry no timezone of their own, and the shop is in Egypt."""
    from datetime import datetime
    from zoneinfo import ZoneInfo
    return datetime.now(ZoneInfo("Africa/Cairo"))


_HOURS_DAYS = {"MONDAY": "الاثنين", "TUESDAY": "الثلاثاء", "WEDNESDAY": "الأربعاء", "THURSDAY": "الخميس",
               "FRIDAY": "الجمعة", "SATURDAY": "السبت", "SUNDAY": "الأحد"}
_WEEK = ("MONDAY", "TUESDAY", "WEDNESDAY", "THURSDAY", "FRIDAY", "SATURDAY", "SUNDAY")
_HOURS_DAYS_EN = {"MONDAY": "Monday", "TUESDAY": "Tuesday", "WEDNESDAY": "Wednesday", "THURSDAY": "Thursday",
                  "FRIDAY": "Friday", "SATURDAY": "Saturday", "SUNDAY": "Sunday"}
_NOW_CUE = re.compile(r"(?:دلوقتي|دلوقت|الآن|الان|now|at the moment)", re.I)


def _clock_text(hhmm, language):
    """09:00 -> 9 الصبح / 9 AM, the way a shop owner says it."""
    match = re.fullmatch(r"(\d{1,2}):(\d{2})", (hhmm or "").strip())
    if not match:
        return hhmm
    hour, minute = int(match.group(1)), int(match.group(2))
    h12 = hour % 12 or 12
    if language != "ar":
        return f"{h12}{f':{minute:02d}' if minute else ''} {'AM' if hour < 12 else 'PM'}"
    word = ("بالليل" if hour == 0 else "بعد نص الليل" if hour < 5 else "الصبح" if hour < 12 else "الضهر" if hour < 17
            else "العصر" if hour < 19 else "بالليل")
    return f"{h12}{f':{minute:02d}' if minute else ''} {word}"


def hours_sentence(hours, language="ar"):
    """The whole week as one natural sentence, the way the owner would say it over the phone."""
    ar = language == "ar"
    names = _HOURS_DAYS if ar else _HOURS_DAYS_EN
    state = {}
    for day in hours:
        key = str(day.dayOfWeek).upper()
        state[key] = ("open", day.opensAt, day.closesAt) if (day.isOpen and day.opensAt and day.closesAt) else ("closed",)
    groups = []
    for key in _WEEK:
        if key not in state:
            continue
        if groups and groups[-1][0] == state[key] and _WEEK.index(groups[-1][1][-1]) == _WEEK.index(key) - 1:
            groups[-1][1].append(key)
        else:
            groups.append((state[key], [key]))

    def _days(keys):
        if len(keys) == 1:
            return names[keys[0]]
        first, last = names[keys[0]], names[keys[-1]]
        if ar:
            return "من " + first + " لل" + last[2:] if last.startswith("ال") else "من " + first + " ل" + last
        return f"{first} to {last}"

    parts = []
    for st, keys in groups:
        if st[0] == "open":
            parts.append(f"{_days(keys)} من {_clock_text(st[1], language)} لـ {_clock_text(st[2], language)}" if ar
                         else f"{_days(keys)} {_clock_text(st[1], language)}-{_clock_text(st[2], language)}")
        else:
            parts.append(f"{_days(keys)} إجازة" if ar else f"closed on {_days(keys)}")
    if not parts:
        return None
    body = parts[0] + "".join("، و" + part for part in parts[1:]) if ar else (
        parts[0] if len(parts) == 1 else ", ".join(parts[:-1]) + ", and " + parts[-1])
    return ("بنشتغل " + body + ".") if ar else ("We're open " + body + ".")


def hours_answer(hours, question, language="ar"):
    """The recorded hours for the day asked about, or whether the shop is open right now.

    Returns None when the question wants the whole schedule, so the caller prints the table instead.
    """
    if not hours:
        return None
    ar = language == "ar"
    names = _HOURS_DAYS

    def _row(day):
        return (f"{names[day.dayOfWeek] if ar else day.dayOfWeek}: "
                + (f"{day.opensAt}–{day.closesAt}" if day.isOpen else ("مغلق" if ar else "closed")))

    asked = _asked_day(question)
    if _NOW_CUE.search(normalize(question or "")) and asked is None:
        # "انتوا فاتحين دلوقتي؟" is answered from the recorded hours and the store's own clock, never
        # guessed: the store is in Egypt, and the schedule carries no timezone of its own.
        now = store_now()
        today = _WEEK[now.weekday()]
        row = next((day for day in hours if str(day.dayOfWeek).upper() == today), None)
        if row is None:
            return None
        if not row.isOpen:
            return ("النهاردة " + names[today] + " إجازة، المحل مقفول." if ar
                    else "Today (" + _HOURS_DAYS_EN[today] + ") is a closed day.")
        clock = now.strftime("%H:%M")
        if row.opensAt <= clock < row.closesAt:
            return (f"أيوه، فاتحين دلوقتي لحد {row.closesAt}." if ar
                    else f"Yes, we are open now until {row.closesAt}.")
        if clock < row.opensAt:
            return (f"لسه مقفولين، بنفتح النهاردة {row.opensAt}." if ar
                    else f"Not yet - we open today at {row.opensAt}.")
        return (f"قفلنا النهاردة {row.closesAt}. بنفتح {row.opensAt} في اليوم اللي بعده." if ar
                else f"We closed today at {row.closesAt}. We open again at {row.opensAt}.")
    if asked is not None:
        row = next((day for day in hours if str(day.dayOfWeek).upper() == asked), None)
        return _row(row) if row is not None else None
    return None


def business_answer(info, question, language):
    _, text = split_greeting(question)
    if _TOTAL_WITH_DELIVERY.search(normalize(text)):
        # The total is the products; the delivery fee is recorded by the owner and never added to the order.
        settings = info.settings
        ar = language == "ar"
        line = ("الإجمالي عندي هو المنتجات بس. رسوم التوصيل المسجلة عند صاحب المحل منفصلة ومش بتتضاف لإجمالي الطلب."
                if ar else
                "The total here is the products only. The recorded delivery fee is separate and is not added to the order total.")
        if settings is not None and settings.deliveryFee is not None:
            line += ((" رسوم التوصيل المسجلة: " if ar else " Recorded delivery fee: ") + f"{settings.deliveryFee:.2f} EGP")
        return line, False
    keys = set(re.findall(r"\w+", text)) - _STOP
    matched = []
    for faq in info.faqs:
        other = normalize(faq.question)
        terms = set(re.findall(r"\w+", other)) - _STOP
        if faq.isActive is not False and (text == other or (len(keys) >= 2 and keys <= terms)):
            matched.append(faq.answer)
    if matched:
        unique = list(dict.fromkeys(matched))
        return (unique[0], False) if len(unique) == 1 else (missing_business_answer(language), True)
    topics = business_topics(question)
    # How returns work is the policy; a grievance about a product she has is the owner's. A question shape with
    # a returns word is the policy, so the complaint topic never answers it as well.
    if ("returns" in topics and "complaint" in topics
            and re.search(r"(?:ينفع|ازاي|إزاي|كيف|ممكن|لو|بتعملوا|how|can i|what if|policy)", normalize(text))):
        topics = tuple(topic for topic in topics if topic != "complaint")
    if not topics and _AREA_ASK.search(normalize(text)):
        # "أنا في جدة": where the store delivers is a delivery question even when no delivery word is used.
        topics = ("delivery_detail",)
    settings = info.settings
    output, missing = [], False
    ar = language == "ar"
    for topic in topics:
        value = None
        if topic == "name":
            value = ("اسم المتجر: " if ar else "Store name: ") + info.business.name
        elif topic in {"address", "phone", "description"}:
            value = getattr(info.business, topic)
        elif topic == "returns" and settings:
            value = settings.returnPolicy
        elif topic == "pickup" and settings and settings.pickupEnabled is not None:
            value = (
                ("الاستلام من الفرع متاح." if ar else "Branch pickup is available.")
                if settings.pickupEnabled else
                ("الاستلام من الفرع غير متاح." if ar else "Branch pickup is unavailable.")
            )
        elif topic == "payment" and settings:
            blocks = [settings.paymentNotes] if settings.paymentNotes and settings.paymentNotes.strip() else []
            if settings.acceptsCash is True:
                blocks.append("الدفع النقدي متاح." if ar else "Cash payment is accepted.")
            elif settings.acceptsCash is False:
                blocks.append("الدفع النقدي غير متاح." if ar else "Cash payment is not available.")
            if settings.acceptsOnlinePayment is True:
                blocks.append("المتجر يقبل الدفع الإلكتروني؛ طريقة الدفع تحتاج تأكيد صاحب المتجر." if ar
                              else "The store accepts online payment; ask the owner to confirm the method.")
            elif settings.acceptsOnlinePayment is False:
                blocks.append("الدفع الإلكتروني غير متاح." if ar else "Online payment is not available.")
            value = "\n".join(blocks) or None
        elif topic in {"delivery", "delivery_detail"} and settings:
            if settings.deliveryEnabled is False:
                value = ("التوصيل غير متاح حسب إعدادات المتجر." if ar else "Delivery is disabled in the store settings.")
                if settings.pickupEnabled is True:
                    value += "\n" + ("بس تقدر تستلم من الفرع." if ar else "You can still pick it up from the branch.")
            else:
                # Only what the store records: the delivery notes and the recorded fee. No "delivery is available"
                # on its own, and the fee is never presented as part of the order total, because it is not charged
                # on the order - it is the owner's recorded delivery charge.
                blocks = []
                if settings.deliveryNotes and settings.deliveryNotes.strip():
                    blocks.append(settings.deliveryNotes.strip())
                # A question about somewhere the notes never mention, on a store that records no fee either, is
                # answered as "not recorded": nothing recorded says the store ships there.
                _notes = settings.deliveryNotes.strip() if (settings.deliveryNotes and settings.deliveryNotes.strip()) else ""
                # "بتشحنوا للسعودية؟" / "أنا في جدة": when the store records where it delivers and the place she
                # names is not in it, say the coverage plainly instead of quoting the notes as if they answered.
                if _notes and _AREA_ASK.search(text):
                    _asked_area = next((word for word in ("السعودية", "السعوديه", "جدة", "جده", "الرياض", "دبي", "الكويت",
                                                          "قطر", "الامارات", "الإمارات", "اسكندرية", "الإسكندرية")
                                        if normalize(word) in normalize(text)), None)
                    if _asked_area and normalize(_asked_area) not in normalize(_notes):
                        blocks.append(("التوصيل عندنا داخل " + _notes + " بس، ومفيش توصيل " + with_lam(_asked_area) + "."
                                       if ar else "Delivery is inside " + _notes + " only; we do not deliver to "
                                                 + _asked_area + "."))
                        value = "\n".join(blocks)
                        output.append(value)
                        continue
                if _AREA_ASK.search(text) and not _notes and settings.deliveryFee is None:
                    value = None
                    output.append(missing_topic_answer("delivery_detail", language))
                    missing = True
                    continue
                _fee_quoted = (f"{settings.deliveryFee:.2f}" if settings.deliveryFee is not None else None)
                if _fee_quoted is not None and not (_notes and (_fee_quoted in _notes or _fee_quoted.rstrip('0').rstrip('.') in _notes)):
                    blocks.append((("رسوم التوصيل المسجلة: " if ar else "Recorded delivery fee: ")
                                   + f"{settings.deliveryFee:.2f} EGP"
                                   + (" (بتتحدد من صاحب المحل ومش بتتضاف لإجمالي الطلب)." if ar
                                      else " (set by the shop owner, not added to the order total).")))
                if settings.deliveryFee is None and blocks:
                    # Something is recorded but no fee: say the fee is unspecified rather than leaving it implied.
                    # With nothing recorded at all the answer is "not recorded" and goes to the owner.
                    blocks.append("رسوم التوصيل غير محددة." if ar else "The delivery fee is unspecified.")
                value = "\n".join(blocks) or None
        elif topic == "hours" and info.workingHours:
            value = hours_answer(info.workingHours, text, language) or hours_sentence(info.workingHours, language)
        if isinstance(value, str) and value.strip():
            output.append(value)
        else:
            output.append(missing_topic_answer(topic, language))
            missing = True
    if not output:
        output.append(missing_business_answer(language))
        missing = True
    return "\n".join(output), missing
