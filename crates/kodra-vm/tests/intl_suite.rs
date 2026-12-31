use kodra_vm::intl::{format_date_locale, format_number_locale};
use kodra_vm::{Value, Vm};
use std::path::Path;
use std::process::Command;

fn eval_js(src: &str) -> String {
    let mut vm = Vm::new();
    let val = vm.eval(src).unwrap_or_else(|e| panic!("eval failed: {e}"));
    vm.val_to_rust_string(val)
}

#[test]
fn intl_namespace_startup_budget_and_supported_values() {
    let mut vm = Vm::new();
    let startup_objs = vm.heap.objects.len();
    assert!(
        startup_objs < 1300,
        "startup object budget exceeded after installing Intl: {startup_objs} (>= 1300)"
    );

    let out = vm
        .eval(
            r#"
            const tag = Object.prototype.toString.call(Intl);
            const cals = Intl.supportedValuesOf("calendar");
            const colls = Intl.supportedValuesOf("collation");
            const currs = Intl.supportedValuesOf("currency");
            const nums = Intl.supportedValuesOf("numberingSystem");
            const tzs = Intl.supportedValuesOf("timeZone");
            const units = Intl.supportedValuesOf("unit");

            let badKeyErr = "";
            try { Intl.supportedValuesOf("invalidKey"); } catch (e) { badKeyErr = e.name; }

            JSON.stringify({
                tag,
                hasGreg: cals.includes("gregory"),
                hasPhonebk: colls.includes("phonebk"),
                hasBRL: currs.includes("BRL") && currs.includes("USD") && currs.includes("EUR"),
                hasLatn: nums.includes("latn"),
                hasSP: tzs.includes("America/Sao_Paulo") && tzs.includes("America/New_York") && tzs.includes("UTC"),
                hasUnit: units.includes("kilometer") && units.includes("celsius") && units.includes("megabyte"),
                badKeyErr,
                descWritable: Object.getOwnPropertyDescriptor(globalThis, "Intl").writable,
                descEnum: Object.getOwnPropertyDescriptor(globalThis, "Intl").enumerable,
                descConf: Object.getOwnPropertyDescriptor(globalThis, "Intl").configurable,
            });
            "#,
        )
        .expect("eval failed");
    let s = vm.val_to_rust_string(out);
    assert_eq!(
        s,
        r#"{"tag":"[object Intl]","hasGreg":true,"hasPhonebk":true,"hasBRL":true,"hasLatn":true,"hasSP":true,"hasUnit":true,"badKeyErr":"RangeError","descWritable":true,"descEnum":false,"descConf":true}"#
    );
}

#[test]
fn intl_bcp47_canonical_locales_and_locale_class() {
    let out = eval_js(
        r#"
        const canon = Intl.getCanonicalLocales(["EN-us", "pt-br", "zh-hans-cn", "en-us", "iw", "in", "art-lojban", "cel-gaulish"]);
        const loc = new Intl.Locale("pt-br-u-ca-gregory-hc-h23-kf-upper-kn-true-nu-latn");
        const fromLoc = Intl.getCanonicalLocales(loc);
        const overr = new Intl.Locale("en-US", {
            region: "gb",
            calendar: "iso8601",
            hourCycle: "h23",
            numeric: true,
            caseFirst: "lower",
            numberingSystem: "latn",
            firstDayOfWeek: "mon",
        });

        let errs = [];
        for (const bad of ["pt_br", "", "en-", "-en", "en--US", "1234", "en-US-u", "en-u-ca-gregory-u-nu-latn", "en-rozaj-rozaj", "no-nyn", "i-klingon", "en-gb-oed", "en-t-root"]) {
            try { Intl.getCanonicalLocales(bad); errs.push("NO_ERR:" + bad); }
            catch (e) { errs.push(e.name); }
        }
        let nonStrErr = "";
        try { Intl.getCanonicalLocales([123]); } catch (e) { nonStrErr = e.name; }
        let nullErr = "";
        try { Intl.getCanonicalLocales(null); } catch (e) { nullErr = e.name; }

        // Sparse array-like holes are skipped per ECMA-402 §9.2.1
        const sparse = { 0: "pt-br", 2: "en-us", length: 3 };
        const sparseCanon = Intl.getCanonicalLocales(sparse);

        JSON.stringify({
            canon,
            fromLoc,
            loc: {
                str: loc.toString(),
                baseName: loc.baseName,
                language: loc.language,
                script: loc.script,
                region: loc.region,
                calendar: loc.calendar,
                hourCycle: loc.hourCycle,
                caseFirst: loc.caseFirst,
                numeric: loc.numeric,
                numberingSystem: loc.numberingSystem,
                max: loc.maximize().toString(),
                min: loc.minimize().toString(),
            },
            overr: {
                str: overr.toString(),
                region: overr.region,
                calendar: overr.calendar,
                hourCycle: overr.hourCycle,
                numeric: overr.numeric,
                caseFirst: overr.caseFirst,
                firstDayOfWeek: overr.firstDayOfWeek,
                weekInfo: overr.getWeekInfo(),
                textInfo: overr.getTextInfo(),
                arDir: new Intl.Locale("ar-SA").getTextInfo().direction,
                brTzs: loc.getTimeZones().includes("America/Sao_Paulo"),
            },
            maxMin: [
                new Intl.Locale("en").maximize().toString(),
                new Intl.Locale("en-Latn-US").minimize().toString(),
                new Intl.Locale("zh").maximize().toString(),
                new Intl.Locale("ja").maximize().toString(),
                new Intl.Locale("ru").maximize().toString(),
            ],
            allRangeErrors: errs.every(e => e === "RangeError"),
            nonStrErr,
            nullErr,
            sparseCanon,
        });
        "#,
    );
    assert_eq!(
        out,
        r#"{"canon":["en-US","pt-BR","zh-Hans-CN","he","id","jbo","xtg"],"fromLoc":["pt-BR-u-ca-gregory-hc-h23-kf-upper-kn-nu-latn"],"loc":{"str":"pt-BR-u-ca-gregory-hc-h23-kf-upper-kn-nu-latn","baseName":"pt-BR","language":"pt","region":"BR","calendar":"gregory","hourCycle":"h23","caseFirst":"upper","numeric":true,"numberingSystem":"latn","max":"pt-Latn-BR-u-ca-gregory-hc-h23-kf-upper-kn-nu-latn","min":"pt-u-ca-gregory-hc-h23-kf-upper-kn-nu-latn"},"overr":{"str":"en-GB-u-ca-iso8601-fw-mon-hc-h23-kf-lower-kn-nu-latn","region":"GB","calendar":"iso8601","hourCycle":"h23","numeric":true,"caseFirst":"lower","firstDayOfWeek":"mon","weekInfo":{"firstDay":1,"weekend":[6,7]},"textInfo":{"direction":"ltr"},"arDir":"rtl","brTzs":true},"maxMin":["en-Latn-US","en","zh-Hans-CN","ja-Jpan-JP","ru-Cyrl-RU"],"allRangeErrors":true,"nonStrErr":"TypeError","nullErr":"TypeError","sparseCanon":["pt-BR","en-US"]}"#
    );
}

#[test]
fn intl_number_format_full_feature_matrix() {
    let out = eval_js(
        r#"
        const brl = new Intl.NumberFormat("pt-BR", { style: "currency", currency: "BRL" });
        const { format: brlFmt } = brl;
        const usd = Intl.NumberFormat("en-US", { style: "currency", currency: "USD" }); // callable without `new`
        const usdAcc = new Intl.NumberFormat("en-US", { style: "currency", currency: "USD", currencySign: "accounting" });
        const eurDe = new Intl.NumberFormat("de-DE", { style: "currency", currency: "EUR" });
        const eurFr = new Intl.NumberFormat("fr-FR", { style: "currency", currency: "EUR" });
        const jpy = new Intl.NumberFormat("ja-JP", { style: "currency", currency: "JPY" });
        const xyz = new Intl.NumberFormat("en-US", { style: "currency", currency: "XYZ" });
        const brlCode = new Intl.NumberFormat("pt-BR", { style: "currency", currency: "BRL", currencyDisplay: "code" });
        const brlName = new Intl.NumberFormat("pt-BR", { style: "currency", currency: "BRL", currencyDisplay: "name" });

        const pctPt = new Intl.NumberFormat("pt-BR", { style: "percent" });
        const kmEn = new Intl.NumberFormat("en-US", { style: "unit", unit: "kilometer", unitDisplay: "short" });
        const kmPt = new Intl.NumberFormat("pt-BR", { style: "unit", unit: "kilometer", unitDisplay: "long" });
        const cels = new Intl.NumberFormat("en-US", { style: "unit", unit: "celsius" });
        const mb = new Intl.NumberFormat("en-US", { style: "unit", unit: "megabyte", unitDisplay: "short" });
        const kmh = new Intl.NumberFormat("en-US", { style: "unit", unit: "kilometer-per-hour" });

        const sci = new Intl.NumberFormat("en-US", { notation: "scientific" });
        const eng = new Intl.NumberFormat("en-US", { notation: "engineering" });
        const cmpEn = new Intl.NumberFormat("en-US", { notation: "compact" });
        const cmpPt = new Intl.NumberFormat("pt-BR", { notation: "compact" });
        const cmpPtLong = new Intl.NumberFormat("pt-BR", { notation: "compact", compactDisplay: "long" });

        const sig = new Intl.NumberFormat("en-US", { minimumSignificantDigits: 3, maximumSignificantDigits: 4 });
        const pad = new Intl.NumberFormat("en-US", { minimumIntegerDigits: 4, minimumFractionDigits: 2, useGrouping: false });
        const strip = new Intl.NumberFormat("en-US", { minimumFractionDigits: 2, trailingZeroDisplay: "stripIfInteger" });

        const signs = [
            new Intl.NumberFormat("en-US").format(-0),
            new Intl.NumberFormat("en-US", { signDisplay: "always" }).format(0),
            new Intl.NumberFormat("en-US", { signDisplay: "always" }).format(-0),
            new Intl.NumberFormat("en-US", { signDisplay: "exceptZero" }).format(0),
            new Intl.NumberFormat("en-US", { signDisplay: "exceptZero" }).format(-0),
            new Intl.NumberFormat("en-US", { signDisplay: "exceptZero" }).format(5),
            new Intl.NumberFormat("en-US", { signDisplay: "negative" }).format(-0),
            new Intl.NumberFormat("en-US", { signDisplay: "negative" }).format(-5),
            new Intl.NumberFormat("en-US", { signDisplay: "never" }).format(-5),
        ];

        const specials = [
            new Intl.NumberFormat("en-US").format(NaN),
            new Intl.NumberFormat("en-US").format(Infinity),
            new Intl.NumberFormat("en-US").format(-Infinity),
            new Intl.NumberFormat("pt-BR").format(12345678901234567890n),
        ];

        let errCurrencyMissing = "";
        try { new Intl.NumberFormat("en-US", { style: "currency" }); } catch (e) { errCurrencyMissing = e.name; }
        let errBadUnit = "";
        try { new Intl.NumberFormat("en-US", { style: "unit", unit: "lightyear" }); } catch (e) { errBadUnit = e.name; }

        JSON.stringify({
            brlPos: brlFmt(1234567.89),
            brlNeg: brl.format(-1234.5),
            boundSame: brl.format === brl.format,
            boundMeta: [brl.format.name, brl.format.length],
            brlParts: brl.formatToParts(1234.56),
            usdPos: usd.format(1234567.89),
            usdAccNeg: usdAcc.format(-42.5),
            eurDe: eurDe.format(1234567.89),
            eurFr: eurFr.format(1234567.89),
            jpy: jpy.format(12345),
            xyz: xyz.format(10),
            brlCode: brlCode.format(50),
            brlName1: brlName.format(1),
            brlName2: brlName.format(2),
            pctPt: pctPt.format(0.256),
            kmEn: kmEn.format(12.5),
            kmPt: kmPt.format(12.5),
            cels: cels.format(25),
            mb: mb.format(512),
            kmh: kmh.format(100),
            sci: sci.format(123456),
            eng: eng.format(123456),
            cmpEn: [cmpEn.format(1200), cmpEn.format(1500000), cmpEn.format(100000)],
            cmpPt: cmpPt.format(1500000),
            cmpPtLong: cmpPtLong.format(1500000),
            sig: [sig.format(1.2), sig.format(12345)],
            pad: pad.format(7),
            strip: [strip.format(5), strip.format(5.5)],
            range: usd.formatRange(3, 5),
            rangeEq: usd.formatRange(3, 3),
            signs,
            specials,
            supported: Intl.NumberFormat.supportedLocalesOf(["pt-BR", "xx-ZZ", "en-US"]),
            resolvedBrl: brl.resolvedOptions(),
            errCurrencyMissing,
            errBadUnit,
        });
        "#,
    );

    assert!(out.contains(r#""brlPos":"R$ 1.234.567,89""#), "unexpected: {out}");
    assert!(out.contains(r#""brlNeg":"-R$ 1.234,50""#), "unexpected: {out}");
    assert!(out.contains(r#""boundSame":true"#), "unexpected: {out}");
    assert!(out.contains(r#""boundMeta":["",1]"#), "unexpected: {out}");
    assert!(out.contains(r#""usdPos":"$1,234,567.89""#), "unexpected: {out}");
    assert!(out.contains(r#""usdAccNeg":"($42.50)""#), "unexpected: {out}");
    assert!(out.contains(r#""eurDe":"1.234.567,89 €""#), "unexpected: {out}");
    assert!(out.contains(r#""eurFr":"1 234 567,89 €""#), "unexpected: {out}");
    assert!(out.contains(r#""jpy":"￥12,345""#), "unexpected: {out}");
    assert!(out.contains(r#""pctPt":"26%""#), "unexpected: {out}");
    assert!(out.contains(r#""kmEn":"12.5 km""#), "unexpected: {out}");
    assert!(out.contains(r#""kmPt":"12,5 quilômetros""#), "unexpected: {out}");
    assert!(out.contains(r#""cels":"25°C""#), "unexpected: {out}");
    assert!(out.contains(r#""mb":"512 MB""#), "unexpected: {out}");
    assert!(out.contains(r#""sci":"1.235E5""#), "unexpected: {out}");
    assert!(out.contains(r#""eng":"123.456E3""#), "unexpected: {out}");
    assert!(out.contains(r#""cmpEn":["1.2K","1.5M","100K"]"#), "unexpected: {out}");
    assert!(out.contains(r#""cmpPt":"1,5 mi""#), "unexpected: {out}");
    assert!(out.contains(r#""pad":"0007.00""#), "unexpected: {out}");
    assert!(out.contains(r#""strip":["5","5.50"]"#), "unexpected: {out}");
    assert!(out.contains(r#""range":"$3.00 – $5.00""#), "unexpected: {out}");
    assert!(out.contains(r#""rangeEq":"~$3.00""#), "unexpected: {out}");
    assert!(out.contains(r#""signs":["-0","+0","-0","0","0","+5","0","-5","5"]"#), "unexpected: {out}");
    assert!(out.contains(r#""specials":["NaN","∞","-∞","12.345.678.901.234.567.890"]"#), "unexpected: {out}");
    assert!(out.contains(r#""supported":["pt-BR","en-US"]"#), "unexpected: {out}");
    assert!(out.contains(r#""errCurrencyMissing":"TypeError""#), "unexpected: {out}");
    assert!(out.contains(r#""errBadUnit":"RangeError""#), "unexpected: {out}");
}

#[test]
fn intl_date_time_format_timezones_dst_and_locales() {
    let out = eval_js(
        r#"
        const summer = new Date("2026-07-15T18:30:45.123Z");
        const winter = new Date("2026-01-15T18:30:45.123Z");

        const spFull = new Intl.DateTimeFormat("pt-BR", { timeZone: "America/Sao_Paulo", dateStyle: "full", timeStyle: "long" });
        const spWinter = new Intl.DateTimeFormat("pt-BR", { timeZone: "America/Sao_Paulo", hour: "2-digit", minute: "2-digit", hour12: false });
        const spSummer = new Intl.DateTimeFormat("pt-BR", { timeZone: "America/Sao_Paulo", hour: "2-digit", minute: "2-digit", hour12: false });

        const ny = new Intl.DateTimeFormat("en-US", { timeZone: "America/New_York", dateStyle: "long", timeStyle: "long" });
        const lon = new Intl.DateTimeFormat("en-GB", { timeZone: "Europe/London", hour: "2-digit", minute: "2-digit", timeZoneName: "short" });
        const par = new Intl.DateTimeFormat("fr-FR", { timeZone: "Europe/Paris", hour: "2-digit", minute: "2-digit", hour12: false });
        const tok = new Intl.DateTimeFormat("ja-JP", { timeZone: "Asia/Tokyo", year: "numeric", month: "2-digit", day: "2-digit", hour: "2-digit", minute: "2-digit", hour12: false });
        const syd = new Intl.DateTimeFormat("en-AU", { timeZone: "Australia/Sydney", hour: "2-digit", minute: "2-digit", hour12: false });
        const gmtPlus3 = new Intl.DateTimeFormat("en-US", { timeZone: "Etc/GMT+3", hour: "2-digit", minute: "2-digit", hour12: false });
        const gmtMinus3 = new Intl.DateTimeFormat("en-US", { timeZone: "Etc/GMT-3", hour: "2-digit", minute: "2-digit", hour12: false });
        const off530 = new Intl.DateTimeFormat("en-US", { timeZone: "+05:30", hour: "2-digit", minute: "2-digit", hour12: false });
        const frac = new Intl.DateTimeFormat("en-US", { timeZone: "UTC", hour: "2-digit", minute: "2-digit", second: "2-digit", fractionalSecondDigits: 3, hour12: false });

        const { format: boundFmt } = spFull;
        let conflictErr = "";
        try { new Intl.DateTimeFormat("en-US", { dateStyle: "short", year: "numeric" }); } catch (e) { conflictErr = e.name; }
        let badTzErr = "";
        try { new Intl.DateTimeFormat("en-US", { timeZone: "Mars/Olympus" }); } catch (e) { badTzErr = e.name; }
        let badDateErr = "";
        try { spFull.format(NaN); } catch (e) { badDateErr = e.name; }

        JSON.stringify({
            spFull: boundFmt(summer),
            // America/Sao_Paulo has NO DST since 2019: UTC 18:30 -> 15:30 in BOTH Jan and Jul!
            spJan: spWinter.format(winter),
            spJul: spSummer.format(summer),
            // New York: EST (-5) in Jan -> 1:30:45 PM EST, EDT (-4) in Jul -> 2:30:45 PM EDT
            nyJan: ny.format(winter),
            nyJul: ny.format(summer),
            // London: GMT (+0) in Jan -> 18:30, BST (+1) in Jul -> 19:30
            lonJan: lon.format(winter),
            lonJul: lon.format(summer),
            // Paris: CET (+1) in Jan -> 19:30, CEST (+2) in Jul -> 20:30
            parJan: par.format(winter),
            parJul: par.format(summer),
            // Tokyo: fixed +9 -> next day 03:30!
            tokJul: tok.format(summer),
            // Sydney: AEDT (+11) in Jan -> 05:30, AEST (+10) in Jul -> 04:30
            sydJan: syd.format(winter),
            sydJul: syd.format(summer),
            // POSIX Etc/GMT sign convention
            gmtPlus3: gmtPlus3.format(summer),
            gmtMinus3: gmtMinus3.format(summer),
            off530: off530.format(summer),
            frac: frac.format(summer),
            range: new Intl.DateTimeFormat("en-US", { timeZone: "UTC" }).formatRange(winter, summer),
            resolved: spFull.resolvedOptions(),
            conflictErr,
            badTzErr,
            badDateErr,
        });
        "#,
    );

    assert!(out.contains(r#""spFull":"quarta-feira, 15 de julho de 2026 às 15:30:45 BRT""#), "unexpected: {out}");
    assert!(out.contains(r#""spJan":"15:30""#), "unexpected: {out}");
    assert!(out.contains(r#""spJul":"15:30""#), "unexpected: {out}");
    assert!(out.contains(r#""nyJan":"January 15, 2026 at 1:30:45 PM EST""#), "unexpected: {out}");
    assert!(out.contains(r#""nyJul":"July 15, 2026 at 2:30:45 PM EDT""#), "unexpected: {out}");
    assert!(out.contains(r#""lonJan":"18:30 GMT""#), "unexpected: {out}");
    assert!(out.contains(r#""lonJul":"19:30 GMT+1""#), "unexpected: {out}");
    assert!(out.contains(r#""parJan":"19:30""#), "unexpected: {out}");
    assert!(out.contains(r#""parJul":"20:30""#), "unexpected: {out}");
    assert!(out.contains(r#""tokJul":"2026/07/16, 03:30""#), "unexpected: {out}");
    assert!(out.contains(r#""sydJan":"05:30""#), "unexpected: {out}");
    assert!(out.contains(r#""sydJul":"04:30""#), "unexpected: {out}");
    assert!(out.contains(r#""gmtPlus3":"15:30""#), "unexpected: {out}");
    assert!(out.contains(r#""gmtMinus3":"21:30""#), "unexpected: {out}");
    assert!(out.contains(r#""off530":"00:00""#), "unexpected: {out}");
    assert!(out.contains(r#""frac":"18:30:45.123""#), "unexpected: {out}");
    assert!(out.contains(r#""conflictErr":"TypeError""#), "unexpected: {out}");
    assert!(out.contains(r#""badTzErr":"RangeError""#), "unexpected: {out}");
    assert!(out.contains(r#""badDateErr":"RangeError""#), "unexpected: {out}");
}

#[test]
fn intl_collator_plural_relative_and_list_formats() {
    let out = eval_js(
        r#"
        // Collator
        const numColl = new Intl.Collator("en-US", { numeric: true });
        const files = ["file10", "file2", "file1", "file20"].sort(numColl.compare);
        const baseColl = new Intl.Collator("pt-BR", { sensitivity: "base" });
        const accColl = new Intl.Collator("pt-BR", { sensitivity: "accent" });
        const caseColl = new Intl.Collator("en-US", { sensitivity: "case", caseFirst: "upper" });
        const punctColl = new Intl.Collator("en-US", { ignorePunctuation: true });
        const ptWords = ["zebra", "água", "abacaxi", "çedilha", "casa", "égua"].sort(new Intl.Collator("pt-BR").compare);

        // PluralRules
        const prEn = new Intl.PluralRules("en-US");
        const prEnOrd = new Intl.PluralRules("en-US", { type: "ordinal" });
        const prPt = new Intl.PluralRules("pt-BR");
        const prRu = new Intl.PluralRules("ru-RU");
        const prJa = new Intl.PluralRules("ja-JP");
        const prEnFrac = new Intl.PluralRules("en-US", { minimumFractionDigits: 1 });

        // RelativeTimeFormat
        const rtfPt = new Intl.RelativeTimeFormat("pt-BR", { numeric: "auto" });
        const rtfPtAlways = new Intl.RelativeTimeFormat("pt-BR", { numeric: "always" });
        const rtfEn = new Intl.RelativeTimeFormat("en-US", { numeric: "auto" });

        // ListFormat
        const lfPtC = new Intl.ListFormat("pt-BR", { type: "conjunction" });
        const lfPtD = new Intl.ListFormat("pt-BR", { type: "disjunction" });
        const lfEnC = new Intl.ListFormat("en-US", { type: "conjunction" });
        const lfEnU = new Intl.ListFormat("en-US", { type: "unit", style: "short" });
        let lfNonStrErr = "";
        try { lfEnC.format(["a", 42]); } catch (e) { lfNonStrErr = e.name; }

        JSON.stringify({
            files,
            baseEq: baseColl.compare("Café", "cafe") === 0,
            accDiff: accColl.compare("cafe", "café") < 0 && accColl.compare("CAFÉ", "café") === 0,
            caseUpperFirst: caseColl.compare("A", "a") < 0,
            punctEq: punctColl.compare("a-b", "ab") === 0,
            ptWords,
            prEn: [0, 1, 2, 1.5].map(n => prEn.select(n)),
            prEnOrd: [1, 2, 3, 4, 11, 12, 13, 21, 22, 23].map(n => prEnOrd.select(n)),
            prEnFrac1: prEnFrac.select(1),
            prPt: [0, 1, 0.5, 1.5, 2, 1000000].map(n => prPt.select(n)),
            prRu: [0, 1, 2, 5, 11, 21, 22, 1.5].map(n => prRu.select(n)),
            prJa: [0, 1, 2].map(n => prJa.select(n)),
            rtfPt: [-2, -1, 0, 1, 3].map(n => rtfPt.format(n, "day")),
            rtfPtAlways: [-1, 1, -5].map(n => rtfPtAlways.format(n, "hour")),
            rtfPtParts: rtfPtAlways.formatToParts(-3, "day"),
            rtfEn: [-1, 0, 1, -2, 3].map(n => rtfEn.format(n, "day")),
            lfPtC: lfPtC.format(["maçã", "banana", "uva"]),
            lfPtD: lfPtD.format(["maçã", "banana", "uva"]),
            lfEnC2: lfEnC.format(["apple", "banana"]),
            lfEnC3: lfEnC.format(["apple", "banana", "grape"]),
            lfEnU: lfEnU.format(["1 ft", "2 in"]),
            lfParts: lfPtC.formatToParts(["a", "b", "c"]),
            lfNonStrErr,
        });
        "#,
    );

    assert!(out.contains(r#""files":["file1","file2","file10","file20"]"#), "unexpected: {out}");
    assert!(out.contains(r#""baseEq":true"#), "unexpected: {out}");
    assert!(out.contains(r#""accDiff":true"#), "unexpected: {out}");
    assert!(out.contains(r#""caseUpperFirst":true"#), "unexpected: {out}");
    assert!(out.contains(r#""punctEq":true"#), "unexpected: {out}");
    assert!(out.contains(r#""ptWords":["abacaxi","água","casa","çedilha","égua","zebra"]"#), "unexpected: {out}");
    assert!(out.contains(r#""prEn":["other","one","other","other"]"#), "unexpected: {out}");
    assert!(out.contains(r#""prEnOrd":["one","two","few","other","other","other","other","one","two","few"]"#), "unexpected: {out}");
    assert!(out.contains(r#""prEnFrac1":"other""#), "unexpected: {out}");
    assert!(out.contains(r#""prPt":["one","one","one","one","other","many"]"#), "unexpected: {out}");
    assert!(out.contains(r#""prRu":["many","one","few","many","many","one","few","other"]"#), "unexpected: {out}");
    assert!(out.contains(r#""prJa":["other","other","other"]"#), "unexpected: {out}");
    assert!(out.contains(r#""rtfPt":["anteontem","ontem","hoje","amanhã","em 3 dias"]"#), "unexpected: {out}");
    assert!(out.contains(r#""rtfPtAlways":["há 1 hora","em 1 hora","há 5 horas"]"#), "unexpected: {out}");
    assert!(out.contains(r#""rtfEn":["yesterday","today","tomorrow","2 days ago","in 3 days"]"#), "unexpected: {out}");
    assert!(out.contains(r#""lfPtC":"maçã, banana e uva""#), "unexpected: {out}");
    assert!(out.contains(r#""lfPtD":"maçã, banana ou uva""#), "unexpected: {out}");
    assert!(out.contains(r#""lfEnC2":"apple and banana""#), "unexpected: {out}");
    assert!(out.contains(r#""lfEnC3":"apple, banana, and grape""#), "unexpected: {out}");
    assert!(out.contains(r#""lfNonStrErr":"TypeError""#), "unexpected: {out}");
}

#[test]
fn intl_shared_contract_rust_hooks_work() {
    let mut vm = Vm::new();
    let pt_br = Value::from_str_id(vm.heap.alloc_str("pt-BR"));
    let opts_brl = vm
        .eval(r#"({ style: "currency", currency: "BRL" })"#)
        .expect("eval opts");
    let num_res = format_number_locale(&mut vm, 1234.56, &[pt_br, opts_brl])
        .expect("format_number_locale failed");
    assert_eq!(num_res.as_deref(), Some("R$\u{00A0}1.234,56"));

    // 2026-07-15T18:30:45.000Z in America/Sao_Paulo (UTC-3) => 15/07/2026, 15:30:45
    let ms = 1784140245000.0;
    let opts_tz = vm
        .eval(r#"({ timeZone: "America/Sao_Paulo" })"#)
        .expect("eval tz opts");
    let date_only = format_date_locale(&mut vm, ms, "date", &[pt_br, opts_tz])
        .expect("format_date_locale date failed");
    assert_eq!(date_only.as_deref(), Some("15/07/2026"));

    let time_only = format_date_locale(&mut vm, ms, "time", &[pt_br, opts_tz])
        .expect("format_date_locale time failed");
    assert_eq!(time_only.as_deref(), Some("15:30:45"));

    let invalid = format_date_locale(&mut vm, f64::NAN, "all", &[pt_br])
        .expect("format_date_locale NaN failed");
    assert_eq!(invalid.as_deref(), Some("Invalid Date"));
}

#[test]
fn intl_gc_stress_keeps_deleted_global_formatters_alive() {
    let mut vm = Vm::new();
    vm.eval(
        r#"
        globalThis.__nf = new Intl.NumberFormat("pt-BR", { style: "currency", currency: "BRL" });
        globalThis.__dtf = new Intl.DateTimeFormat("pt-BR", { timeZone: "America/Sao_Paulo", dateStyle: "short", timeStyle: "short" });
        globalThis.__coll = new Intl.Collator("en-US", { numeric: true });
        globalThis.__fnFmt = globalThis.__nf.format;
        globalThis.__fnCmp = globalThis.__coll.compare;
        delete globalThis.Intl;
        let junk = [];
        for (let i = 0; i < 5000; i++) {
            junk.push({ a: i, s: "x" + i });
            if (junk.length > 200) junk = [];
        }
        "#,
    )
    .expect("setup eval failed");
    vm.collect_garbage();
    vm.collect_garbage();
    let val = vm
        .eval(
            r#"
            JSON.stringify([
                globalThis.__fnFmt(99.9),
                globalThis.__dtf.format(new Date("2026-07-15T18:30:00Z")),
                ["a10", "a2", "a1"].sort(globalThis.__fnCmp),
            ]);
            "#,
        )
        .expect("post-GC eval failed");
    let s = vm.val_to_rust_string(val);
    assert_eq!(s, r#"["R$ 99,90","15/07/2026, 15:30",["a1","a2","a10"]]"#);
}

#[test]
fn intl_live_parity_against_node_v26() {
    let node_bin = std::env::var("NODE_BIN")
        .ok()
        .filter(|s| !s.is_empty())
        .or_else(|| {
            std::env::var("HOME")
                .ok()
                .filter(|s| !s.is_empty())
                .map(|h| format!("{h}/.local/opt/bench-runtimes/node-v26.15.0-linux-x64/bin/node"))
        })
        .unwrap_or_default();
    if node_bin.is_empty() || !Path::new(&node_bin).exists() {
        return;
    }
    let node_bin = node_bin.as_str();

    let parity_script = r#"
const dSummer = new Date("2026-07-15T18:30:45.123Z");
const dWinter = new Date("2026-01-15T18:30:45.123Z");
const res = {
    canonical: Intl.getCanonicalLocales(["EN-us", "pt-br", "zh-hans-cn", "en-us"]),
    locale: (() => {
        const l = new Intl.Locale("pt-br-u-ca-gregory-hc-h23-kf-upper-kn-true-nu-latn");
        return [l.toString(), l.baseName, l.language, l.region, l.calendar, l.hourCycle, l.caseFirst, l.numeric, l.numberingSystem, l.maximize().toString(), l.minimize().toString()];
    })(),
    localeMaxMin: [
        new Intl.Locale("en").maximize().toString(),
        new Intl.Locale("en-Latn-US").minimize().toString(),
        new Intl.Locale("pt").maximize().toString(),
        new Intl.Locale("zh").maximize().toString(),
        new Intl.Locale("ja").maximize().toString(),
        new Intl.Locale("ru").maximize().toString(),
    ],
    nfBrl: new Intl.NumberFormat("pt-BR", { style: "currency", currency: "BRL" }).format(1234567.89),
    nfBrlNeg: new Intl.NumberFormat("pt-BR", { style: "currency", currency: "BRL" }).format(-1234.5),
    nfBrlParts: new Intl.NumberFormat("pt-BR", { style: "currency", currency: "BRL" }).formatToParts(1234.56),
    nfUsd: new Intl.NumberFormat("en-US", { style: "currency", currency: "USD" }).format(1234567.89),
    nfUsdNeg: new Intl.NumberFormat("en-US", { style: "currency", currency: "USD" }).format(-1234.5),
    nfDeEur: new Intl.NumberFormat("de-DE", { style: "currency", currency: "EUR" }).format(1234567.89),
    nfFrEur: new Intl.NumberFormat("fr-FR", { style: "currency", currency: "EUR" }).format(1234567.89),
    nfJaJpy: new Intl.NumberFormat("ja-JP", { style: "currency", currency: "JPY" }).format(12345),
    nfCompactPt: new Intl.NumberFormat("pt-BR", { notation: "compact" }).format(1500000),
    nfCompactEn: new Intl.NumberFormat("en-US", { notation: "compact" }).format(1500000),
    nfPctPt: new Intl.NumberFormat("pt-BR", { style: "percent" }).format(0.256),
    nfKmEn: new Intl.NumberFormat("en-US", { style: "unit", unit: "kilometer", unitDisplay: "short" }).format(12.5),
    nfKmPt: new Intl.NumberFormat("pt-BR", { style: "unit", unit: "kilometer", unitDisplay: "long" }).format(12.5),
    nfSci: new Intl.NumberFormat("en-US", { notation: "scientific" }).format(123456),
    nfEng: new Intl.NumberFormat("en-US", { notation: "engineering" }).format(123456),
    nfRange: new Intl.NumberFormat("en-US", { style: "currency", currency: "USD" }).formatRange(3, 5),
    nfRangeEq: new Intl.NumberFormat("en-US", { style: "currency", currency: "USD" }).formatRange(3, 3),
    nfSigns: [
        new Intl.NumberFormat("en-US").format(-0),
        new Intl.NumberFormat("en-US", { signDisplay: "always" }).format(0),
        new Intl.NumberFormat("en-US", { signDisplay: "exceptZero" }).format(0),
        new Intl.NumberFormat("en-US", { signDisplay: "exceptZero" }).format(-0),
        new Intl.NumberFormat("en-US", { signDisplay: "negative" }).format(-0),
        new Intl.NumberFormat("en-US", { signDisplay: "never" }).format(-5),
    ],
    nfBigInt: new Intl.NumberFormat("pt-BR").format(12345678901234567890n),
    dtfPtFull: new Intl.DateTimeFormat("pt-BR", { timeZone: "America/Sao_Paulo", dateStyle: "full", timeStyle: "long" }).format(dSummer),
    dtfPtShort: new Intl.DateTimeFormat("pt-BR", { timeZone: "America/Sao_Paulo", dateStyle: "short", timeStyle: "short" }).format(dSummer),
    dtfPtMed: new Intl.DateTimeFormat("pt-BR", { timeZone: "America/Sao_Paulo", dateStyle: "medium", timeStyle: "medium" }).format(dSummer),
    dtfNySum: new Intl.DateTimeFormat("en-US", { timeZone: "America/New_York", dateStyle: "long", timeStyle: "long" }).format(dSummer),
    dtfNyWin: new Intl.DateTimeFormat("en-US", { timeZone: "America/New_York", dateStyle: "long", timeStyle: "long" }).format(dWinter),
    dtfEnDef: new Intl.DateTimeFormat("en-US", { timeZone: "UTC" }).format(dSummer),
    dtfPtDef: new Intl.DateTimeFormat("pt-BR", { timeZone: "America/Sao_Paulo" }).format(dSummer),
    dtfEnCaIso: new Intl.DateTimeFormat("en-CA", { timeZone: "America/Sao_Paulo", year: "numeric", month: "2-digit", day: "2-digit" }).format(dSummer),
    dtfEnCaDef: new Intl.DateTimeFormat("en-CA", { timeZone: "America/Sao_Paulo" }).format(dWinter),
    dtfEnCaShort: new Intl.DateTimeFormat("en-CA", { timeZone: "America/Sao_Paulo", dateStyle: "short" }).format(dWinter),
    dtfEnCaMed: new Intl.DateTimeFormat("en-CA", { timeZone: "America/Sao_Paulo", dateStyle: "medium" }).format(dWinter),
    dtfFrCaIso: new Intl.DateTimeFormat("fr-CA", { timeZone: "America/Sao_Paulo", year: "numeric", month: "2-digit", day: "2-digit" }).format(dWinter),
    dtfFrCaShort: new Intl.DateTimeFormat("fr-CA", { timeZone: "America/Sao_Paulo", dateStyle: "short" }).format(dWinter),
    dtfSvSeIso: new Intl.DateTimeFormat("sv-SE", { timeZone: "America/Sao_Paulo", year: "numeric", month: "2-digit", day: "2-digit" }).format(dWinter),
    dtfSvSeShort: new Intl.DateTimeFormat("sv-SE", { timeZone: "America/Sao_Paulo", dateStyle: "short" }).format(dWinter),
    dtfEtcPlus: new Intl.DateTimeFormat("en-US", { timeZone: "Etc/GMT+3", hour: "2-digit", minute: "2-digit", hour12: false }).format(dSummer),
    dtfEtcMinus: new Intl.DateTimeFormat("en-US", { timeZone: "Etc/GMT-3", hour: "2-digit", minute: "2-digit", hour12: false }).format(dSummer),
    dtfLocales: ["es-ES", "fr-FR", "de-DE", "it-IT", "ja-JP", "zh-CN"].map(loc =>
        new Intl.DateTimeFormat(loc, { timeZone: "UTC", dateStyle: "full", timeStyle: "short" }).format(dSummer)
    ),
    collNum: ["item10", "item2", "item1", "item20"].sort(new Intl.Collator("en-US", { numeric: true }).compare),
    prEn: [0, 1, 2, 5, 1.5].map(n => new Intl.PluralRules("en-US").select(n)),
    prEnOrd: [0, 1, 2, 3, 4, 11, 12, 13, 21, 22, 23, 101].map(n => new Intl.PluralRules("en-US", { type: "ordinal" }).select(n)),
    prPt: [0, 1, 2, 5, 0.5, 1.5, 1000000].map(n => new Intl.PluralRules("pt-BR").select(n)),
    prRu: [0, 1, 2, 3, 4, 5, 11, 12, 21, 22, 25, 1.5].map(n => new Intl.PluralRules("ru-RU").select(n)),
    prFr: [0, 1, 2, 1000000].map(n => new Intl.PluralRules("fr-FR").select(n)),
    rtfPt: [-2, -1, 0, 1, 3].map(n => new Intl.RelativeTimeFormat("pt-BR", { numeric: "auto" }).format(n, "day")),
    rtfPtAlways: [-1, 1, -5].map(n => new Intl.RelativeTimeFormat("pt-BR", { numeric: "always" }).format(n, "hour")),
    rtfPtParts: new Intl.RelativeTimeFormat("pt-BR", { numeric: "always" }).formatToParts(-3, "day"),
    rtfEn: [-1, 0, 1, -2, 3].map(n => new Intl.RelativeTimeFormat("en-US", { numeric: "auto" }).format(n, "day")),
    rtfMulti: ["es-ES", "fr-FR", "de-DE", "it-IT", "ja-JP", "zh-CN"].map(loc =>
        [-1, 0, 1, 3].map(n => new Intl.RelativeTimeFormat(loc, { numeric: "auto" }).format(n, "day"))
    ),
    lfPtConj: new Intl.ListFormat("pt-BR", { type: "conjunction" }).format(["maca", "banana", "uva"]),
    lfPtDisj: new Intl.ListFormat("pt-BR", { type: "disjunction" }).format(["maca", "banana", "uva"]),
    lfEnConj: new Intl.ListFormat("en-US", { type: "conjunction" }).format(["apple", "banana", "grape"]),
    lfEnConj2: new Intl.ListFormat("en-US", { type: "conjunction" }).format(["apple", "banana"]),
    lfEnDisj: new Intl.ListFormat("en-US", { type: "disjunction" }).format(["apple", "banana", "grape"]),
    lfMulti: ["es-ES", "fr-FR", "de-DE", "it-IT", "ja-JP", "zh-CN"].map(loc =>
        new Intl.ListFormat(loc, { type: "conjunction" }).format(["A", "B", "C"])
    ),
    lfParts: new Intl.ListFormat("pt-BR", { type: "conjunction" }).formatToParts(["a", "b", "c"]),
};
"#;

    let kodra_out = eval_js(&format!("{parity_script}\nJSON.stringify(res);"));

    let node_script = format!("process.stdout.write((() => {{ {parity_script}\nreturn JSON.stringify(res); }})());");
    let node_res = Command::new(node_bin)
        .arg("-e")
        .arg(&node_script)
        .output()
        .expect("failed to invoke Node v26");
    assert!(
        node_res.status.success(),
        "Node v26 failed: {}",
        String::from_utf8_lossy(&node_res.stderr)
    );
    let node_out = String::from_utf8(node_res.stdout).expect("invalid UTF-8 from Node");

    assert_eq!(
        kodra_out, node_out,
        "Kodra Intl output diverged from Node v26.15.0!"
    );
}

#[test]
fn intl_datetime_iso_ymd_locales_en_ca_fr_ca_sv_se() {
    let out = eval_js(
        r#"
        const d1 = new Date("2026-12-24T20:00:00Z");
        const d2 = new Date("2026-01-05T15:30:00Z");
        const ymd = new Intl.DateTimeFormat("en-CA", {
            timeZone: "America/Sao_Paulo",
            year: "numeric",
            month: "2-digit",
            day: "2-digit",
        }).format(d1);
        const parsed = new Date(ymd + "T12:00:00Z").toISOString();
        JSON.stringify({
            ymd,
            parsed,
            enCaDef: new Intl.DateTimeFormat("en-CA", { timeZone: "America/Sao_Paulo" }).format(d2),
            enCaShort: new Intl.DateTimeFormat("en-CA", { timeZone: "America/Sao_Paulo", dateStyle: "short" }).format(d2),
            enCaMed: new Intl.DateTimeFormat("en-CA", { timeZone: "America/Sao_Paulo", dateStyle: "medium" }).format(d2),
            enCaNum: new Intl.DateTimeFormat("en-CA", { timeZone: "America/Sao_Paulo", year: "numeric", month: "numeric", day: "numeric" }).format(d2),
            enCaMd: new Intl.DateTimeFormat("en-CA", { timeZone: "America/Sao_Paulo", month: "2-digit", day: "2-digit" }).format(d2),
            enCaParts: new Intl.DateTimeFormat("en-CA", { timeZone: "America/Sao_Paulo", year: "numeric", month: "2-digit", day: "2-digit" }).formatToParts(d2),
            frCaIso: new Intl.DateTimeFormat("fr-CA", { timeZone: "America/Sao_Paulo", year: "numeric", month: "2-digit", day: "2-digit" }).format(d2),
            frCaMed: new Intl.DateTimeFormat("fr-CA", { timeZone: "America/Sao_Paulo", dateStyle: "medium" }).format(d2),
            svSeIso: new Intl.DateTimeFormat("sv-SE", { timeZone: "America/Sao_Paulo", year: "numeric", month: "2-digit", day: "2-digit" }).format(d2),
            svShort: new Intl.DateTimeFormat("sv", { timeZone: "America/Sao_Paulo", dateStyle: "short" }).format(d2),
        });
        "#,
    );
    assert!(out.contains(r#""ymd":"2026-12-24""#), "got: {out}");
    assert!(out.contains(r#""parsed":"2026-12-24T12:00:00.000Z""#), "got: {out}");
    assert!(out.contains(r#""enCaDef":"2026-01-05""#), "got: {out}");
    assert!(out.contains(r#""enCaShort":"2026-01-05""#), "got: {out}");
    assert!(out.contains(r#""enCaMed":"Jan 5, 2026""#), "got: {out}");
    assert!(out.contains(r#""enCaNum":"2026-01-05""#), "got: {out}");
    assert!(out.contains(r#""enCaMd":"01-05""#), "got: {out}");
    assert!(
        out.contains(r#""enCaParts":[{"type":"year","value":"2026"},{"type":"literal","value":"-"},{"type":"month","value":"01"},{"type":"literal","value":"-"},{"type":"day","value":"05"}]"#),
        "got: {out}"
    );
    assert!(out.contains(r#""frCaIso":"2026-01-05""#), "got: {out}");
    assert!(out.contains(r#""frCaMed":"5 janv. 2026""#), "got: {out}");
    assert!(out.contains(r#""svSeIso":"2026-01-05""#), "got: {out}");
    assert!(out.contains(r#""svShort":"2026-01-05""#), "got: {out}");
}

#[test]
fn intl_diff_fuzz_structural_locale_regressions() {
    let out = eval_js(
        r#"
        const d = new Date("2026-01-05T15:30:00Z");
        const ymd2 = { timeZone: "UTC", year: "numeric", month: "2-digit", day: "2-digit" };
        JSON.stringify({
            // lt-LT must be in SUPPORTED_LOCALES and format ISO YYYY-MM-DD (not en-US MDY!)
            ltResolved: new Intl.DateTimeFormat("lt-LT").resolvedOptions().locale,
            ltDef: new Intl.DateTimeFormat("lt-LT", { timeZone: "UTC" }).format(d),
            ltShort: new Intl.DateTimeFormat("lt-LT", { timeZone: "UTC", dateStyle: "short" }).format(d),
            ltMed: new Intl.DateTimeFormat("lt-LT", { timeZone: "UTC", dateStyle: "medium" }).format(d),
            ltYmd2: new Intl.DateTimeFormat("lt-LT", ymd2).format(d),
            ltDec: new Intl.NumberFormat("lt-LT").format(1234.56),
            // hu-HU uses dotted YMD with trailing dot and comma decimal / space min2 grouping
            huDef: new Intl.DateTimeFormat("hu-HU", { timeZone: "UTC" }).format(d),
            huYmd2: new Intl.DateTimeFormat("hu-HU", ymd2).format(d),
            huDec: [new Intl.NumberFormat("hu-HU").format(1234.56), new Intl.NumberFormat("hu-HU").format(1234567.89)],
            // ko-KR uses dotted YMD with trailing dot
            koDef: new Intl.DateTimeFormat("ko-KR", { timeZone: "UTC" }).format(d),
            koShort: new Intl.DateTimeFormat("ko-KR", { timeZone: "UTC", dateStyle: "short" }).format(d),
            koYmd2: new Intl.DateTimeFormat("ko-KR", ymd2).format(d),
            // nl-NL (-), da-DK (.), cs-CZ (. ), en-GB/AU (2-digit default), de-DE (unpadded default)
            nlYmd2: new Intl.DateTimeFormat("nl-NL", ymd2).format(d),
            daYmd2: new Intl.DateTimeFormat("da-DK", ymd2).format(d),
            csYmd2: new Intl.DateTimeFormat("cs-CZ", ymd2).format(d),
            enGbDef: new Intl.DateTimeFormat("en-GB", { timeZone: "UTC" }).format(d),
            enAuDef: new Intl.DateTimeFormat("en-AU", { timeZone: "UTC" }).format(d),
            deDef: new Intl.DateTimeFormat("de-DE", { timeZone: "UTC" }).format(d),
            // NumberFormat grouping & currency sign
            nbDec: new Intl.NumberFormat("nb-NO").format(1234.56),
            itDec: [new Intl.NumberFormat("it-IT").format(1234.56), new Intl.NumberFormat("it-IT").format(1234567.89)],
            frCaDec: new Intl.NumberFormat("fr-CA").format(1234.56),
            nlCurNeg: new Intl.NumberFormat("nl-NL", { style: "currency", currency: "EUR" }).format(-42.9),
            arCur: new Intl.NumberFormat("ar-SA", { style: "currency", currency: "EUR" }).format(1234.56),
        });
        "#,
    );
    assert!(out.contains(r#""ltResolved":"lt-LT""#), "got: {out}");
    assert!(out.contains(r#""ltDef":"2026-01-05""#), "got: {out}");
    assert!(out.contains(r#""ltShort":"2026-01-05""#), "got: {out}");
    assert!(out.contains(r#""ltMed":"2026-01-05""#), "got: {out}");
    assert!(out.contains(r#""ltYmd2":"2026-01-05""#), "got: {out}");
    assert!(out.contains("\"ltDec\":\"1\u{00A0}234,56\""), "got: {out}");
    assert!(out.contains(r#""huDef":"2026. 01. 05.""#), "got: {out}");
    assert!(out.contains(r#""huYmd2":"2026. 01. 05.""#), "got: {out}");
    assert!(out.contains("\"huDec\":[\"1234,56\",\"1\u{00A0}234\u{00A0}567,89\"]"), "got: {out}");
    assert!(out.contains(r#""koDef":"2026. 1. 5.""#), "got: {out}");
    assert!(out.contains(r#""koShort":"26. 1. 5.""#), "got: {out}");
    assert!(out.contains(r#""koYmd2":"2026. 01. 05.""#), "got: {out}");
    assert!(out.contains(r#""nlYmd2":"05-01-2026""#), "got: {out}");
    assert!(out.contains(r#""daYmd2":"05.01.2026""#), "got: {out}");
    assert!(out.contains(r#""csYmd2":"05. 01. 2026""#), "got: {out}");
    assert!(out.contains(r#""enGbDef":"05/01/2026""#), "got: {out}");
    assert!(out.contains(r#""enAuDef":"05/01/2026""#), "got: {out}");
    assert!(out.contains(r#""deDef":"5.1.2026""#), "got: {out}");
    assert!(out.contains("\"nbDec\":\"1\u{00A0}234,56\""), "got: {out}");
    assert!(out.contains(r#""itDec":["1234,56","1.234.567,89"]"#), "got: {out}");
    assert!(out.contains("\"frCaDec\":\"1\u{00A0}234,56\""), "got: {out}");
    assert!(out.contains("\"nlCurNeg\":\"€\u{00A0}-42,90\""), "got: {out}");
    assert!(out.contains("\"arCur\":\"1,234.56\u{00A0}€\""), "got: {out}");
}
