//! Colour constants of the `-fx` language: the named colours, `#hex`
//! values and the `rgb()` / `rgba()` / `gray()` / `hsl()` forms.
//!
//! The names are the CSS named colours (data from the CSS Color
//! specification's table), plus `grey` / `gray` at the X11 value and
//! `gray0` … `gray100` percentages, as the validator resolves them.

/// `(name, 0xRRGGBB)`, sorted by name.
const NAMED: &[(&str, u32)] = &[
    ("aliceblue", 0xf0f8ff),
    ("antiquewhite", 0xfaebd7),
    ("aqua", 0x00ffff),
    ("aquamarine", 0x7fffd4),
    ("azure", 0xf0ffff),
    ("beige", 0xf5f5dc),
    ("bisque", 0xffe4c4),
    ("black", 0x000000),
    ("blanchedalmond", 0xffebcd),
    ("blue", 0x0000ff),
    ("blueviolet", 0x8a2be2),
    ("brown", 0xa52a2a),
    ("burlywood", 0xdeb887),
    ("cadetblue", 0x5f9ea0),
    ("chartreuse", 0x7fff00),
    ("chocolate", 0xd2691e),
    ("coral", 0xff7f50),
    ("cornflowerblue", 0x6495ed),
    ("cornsilk", 0xfff8dc),
    ("crimson", 0xdc143c),
    ("cyan", 0x00ffff),
    ("darkblue", 0x00008b),
    ("darkcyan", 0x008b8b),
    ("darkgoldenrod", 0xb8860b),
    ("darkgray", 0xa9a9a9),
    ("darkgreen", 0x006400),
    ("darkgrey", 0xa9a9a9),
    ("darkkhaki", 0xbdb76b),
    ("darkmagenta", 0x8b008b),
    ("darkolivegreen", 0x556b2f),
    ("darkorange", 0xff8c00),
    ("darkorchid", 0x9932cc),
    ("darkred", 0x8b0000),
    ("darksalmon", 0xe9967a),
    ("darkseagreen", 0x8fbc8f),
    ("darkslateblue", 0x483d8b),
    ("darkslategray", 0x2f4f4f),
    ("darkslategrey", 0x2f4f4f),
    ("darkturquoise", 0x00ced1),
    ("darkviolet", 0x9400d3),
    ("deeppink", 0xff1493),
    ("deepskyblue", 0x00bfff),
    ("dimgray", 0x696969),
    ("dimgrey", 0x696969),
    ("dodgerblue", 0x1e90ff),
    ("firebrick", 0xb22222),
    ("floralwhite", 0xfffaf0),
    ("forestgreen", 0x228b22),
    ("fuchsia", 0xff00ff),
    ("gainsboro", 0xdcdcdc),
    ("ghostwhite", 0xf8f8ff),
    ("gold", 0xffd700),
    ("goldenrod", 0xdaa520),
    ("gray", 0xbebebe),
    ("green", 0x008000),
    ("greenyellow", 0xadff2f),
    ("grey", 0xbebebe),
    ("honeydew", 0xf0fff0),
    ("hotpink", 0xff69b4),
    ("indianred", 0xcd5c5c),
    ("indigo", 0x4b0082),
    ("ivory", 0xfffff0),
    ("khaki", 0xf0e68c),
    ("lavender", 0xe6e6fa),
    ("lavenderblush", 0xfff0f5),
    ("lawngreen", 0x7cfc00),
    ("lemonchiffon", 0xfffacd),
    ("lightblue", 0xadd8e6),
    ("lightcoral", 0xf08080),
    ("lightcyan", 0xe0ffff),
    ("lightgoldenrodyellow", 0xfafad2),
    ("lightgray", 0xd3d3d3),
    ("lightgreen", 0x90ee90),
    ("lightgrey", 0xd3d3d3),
    ("lightpink", 0xffb6c1),
    ("lightsalmon", 0xffa07a),
    ("lightseagreen", 0x20b2aa),
    ("lightskyblue", 0x87cefa),
    ("lightslategray", 0x778899),
    ("lightslategrey", 0x778899),
    ("lightsteelblue", 0xb0c4de),
    ("lightyellow", 0xffffe0),
    ("lime", 0x00ff00),
    ("limegreen", 0x32cd32),
    ("linen", 0xfaf0e6),
    ("magenta", 0xff00ff),
    ("maroon", 0x800000),
    ("mediumaquamarine", 0x66cdaa),
    ("mediumblue", 0x0000cd),
    ("mediumorchid", 0xba55d3),
    ("mediumpurple", 0x9370db),
    ("mediumseagreen", 0x3cb371),
    ("mediumslateblue", 0x7b68ee),
    ("mediumspringgreen", 0x00fa9a),
    ("mediumturquoise", 0x48d1cc),
    ("mediumvioletred", 0xc71585),
    ("midnightblue", 0x191970),
    ("mintcream", 0xf5fffa),
    ("mistyrose", 0xffe4e1),
    ("moccasin", 0xffe4b5),
    ("navajowhite", 0xffdead),
    ("navy", 0x000080),
    ("oldlace", 0xfdf5e6),
    ("olive", 0x808000),
    ("olivedrab", 0x6b8e23),
    ("orange", 0xffa500),
    ("orangered", 0xff4500),
    ("orchid", 0xda70d6),
    ("palegoldenrod", 0xeee8aa),
    ("palegreen", 0x98fb98),
    ("paleturquoise", 0xafeeee),
    ("palevioletred", 0xdb7093),
    ("papayawhip", 0xffefd5),
    ("peachpuff", 0xffdab9),
    ("peru", 0xcd853f),
    ("pink", 0xffc0cb),
    ("plum", 0xdda0dd),
    ("powderblue", 0xb0e0e6),
    ("purple", 0x800080),
    ("rebeccapurple", 0x663399),
    ("red", 0xff0000),
    ("rosybrown", 0xbc8f8f),
    ("royalblue", 0x4169e1),
    ("saddlebrown", 0x8b4513),
    ("salmon", 0xfa8072),
    ("sandybrown", 0xf4a460),
    ("seagreen", 0x2e8b57),
    ("seashell", 0xfff5ee),
    ("sienna", 0xa0522d),
    ("silver", 0xc0c0c0),
    ("skyblue", 0x87ceeb),
    ("slateblue", 0x6a5acd),
    ("slategray", 0x708090),
    ("slategrey", 0x708090),
    ("snow", 0xfffafa),
    ("springgreen", 0x00ff7f),
    ("steelblue", 0x4682b4),
    ("tan", 0xd2b48c),
    ("teal", 0x008080),
    ("thistle", 0xd8bfd8),
    ("tomato", 0xff6347),
    ("turquoise", 0x40e0d0),
    ("violet", 0xee82ee),
    ("wheat", 0xf5deb3),
    ("white", 0xffffff),
    ("whitesmoke", 0xf5f5f5),
    ("yellow", 0xffff00),
    ("yellowgreen", 0x9acd32),
];

/// Every colour name of the table.
#[doc(hidden)]
pub fn names() -> impl Iterator<Item = &'static str> {
    NAMED.iter().map(|(n, _)| *n)
}

/// The colour a name stands for, as normalised RGBA (case-insensitive):
/// a named colour, `none` / `transparent`, or `gray0` … `gray100`.
pub(crate) fn named(name: &str) -> Option<[f64; 4]> {
    let lower = name.to_ascii_lowercase();
    if lower == "none" || lower == "transparent" {
        return Some([0.0; 4]);
    }
    if let Ok(i) = NAMED.binary_search_by(|(n, _)| (*n).cmp(lower.as_str())) {
        let v = NAMED[i].1;
        let ch = |shift: u32| ((v >> shift) & 0xff) as f64 / 255.0;
        return Some([ch(16), ch(8), ch(0), 1.0]);
    }
    // A percentage of white, held as an 8-bit code.
    let percent = lower
        .strip_prefix("gray")
        .or_else(|| lower.strip_prefix("grey"))?;
    if percent.is_empty() || percent.len() > 3 || !percent.bytes().all(|b| b.is_ascii_digit()) {
        return None;
    }
    let p: u32 = percent.parse().ok().filter(|p| *p <= 100)?;
    // (Half a code rounds down: 50 % is 127, as measured.)
    let v = (p as f64 * 255.0 / 100.0 - 0.5).ceil().max(0.0) / 255.0;
    Some([v, v, v, 1.0])
}

/// A `#` colour from its hex digits: `rgb`, `rgba`, `rrggbb`,
/// `rrggbbaa`, `rrrrggggbbbb` or `rrrrggggbbbbaaaa`.
pub(crate) fn hex(digits: &str) -> Option<[f64; 4]> {
    if !digits.bytes().all(|b| b.is_ascii_hexdigit()) {
        return None;
    }
    let (per, count) = match digits.len() {
        3 => (1, 3),
        4 => (1, 4),
        6 => (2, 3),
        8 => (2, 4),
        12 => (4, 3),
        16 => (4, 4),
        _ => return None,
    };
    let full = ((1u32 << (4 * per)) - 1) as f64;
    let mut c = [0.0, 0.0, 0.0, 1.0];
    for (i, slot) in c.iter_mut().take(count).enumerate() {
        let v = u32::from_str_radix(&digits[i * per..(i + 1) * per], 16).ok()?;
        *slot = v as f64 / full;
    }
    Some(c)
}

/// A functional colour: `rgb(…)`, `rgba(…)`, `gray(…)`, `graya(…)`,
/// `hsl(…)` or `hsla(…)`, given the name and the text between the
/// parentheses. Components are numbers on the 0–255 scale or
/// percentages; hue is in degrees; alpha is `0..=1` or a percentage.
pub(crate) fn functional(name: &str, body: &str) -> Option<[f64; 4]> {
    let parts: Vec<&str> = body
        .split(|c: char| c == ',' || c.is_ascii_whitespace() || c == '/')
        .filter(|p| !p.is_empty())
        .collect();
    let value = |text: &str, full: f64| -> Option<f64> {
        let v = match text.strip_suffix('%') {
            Some(p) => p.parse::<f64>().ok()? / 100.0,
            None => text.parse::<f64>().ok()? / full,
        };
        v.is_finite().then_some(v.clamp(0.0, 1.0))
    };
    let alpha = |i: usize| -> Option<f64> {
        match parts.get(i) {
            None => Some(1.0),
            Some(t) => value(t, 1.0),
        }
    };
    match name {
        "rgb" | "rgba" | "srgb" | "srgba" if (3..=4).contains(&parts.len()) => Some([
            value(parts[0], 255.0)?,
            value(parts[1], 255.0)?,
            value(parts[2], 255.0)?,
            alpha(3)?,
        ]),
        "gray" | "grey" | "graya" | "greya" if (1..=2).contains(&parts.len()) => {
            let v = value(parts[0], 255.0)?;
            Some([v, v, v, alpha(1)?])
        }
        "hsl" | "hsla" if (3..=4).contains(&parts.len()) => {
            let hue = parts[0].parse::<f64>().ok().filter(|h| h.is_finite())?;
            let (sat, light) = (value(parts[1], 255.0)?, value(parts[2], 255.0)?);
            let chroma = (1.0 - (2.0 * light - 1.0).abs()) * sat;
            let sextant = hue.rem_euclid(360.0) / 60.0;
            let x = chroma * (1.0 - (sextant % 2.0 - 1.0).abs());
            let (r, g, b) = match sextant as u32 {
                0 => (chroma, x, 0.0),
                1 => (x, chroma, 0.0),
                2 => (0.0, chroma, x),
                3 => (0.0, x, chroma),
                4 => (x, 0.0, chroma),
                _ => (chroma, 0.0, x),
            };
            let m = light - chroma / 2.0;
            Some([r + m, g + m, b + m, alpha(3)?])
        }
        _ => None,
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn the_table_is_sorted_and_names_resolve() {
        assert!(NAMED.windows(2).all(|p| p[0].0 < p[1].0));
        assert_eq!(named("Orange"), Some([1.0, 165.0 / 255.0, 0.0, 1.0]));
        assert_eq!(named("green"), Some([0.0, 128.0 / 255.0, 0.0, 1.0]));
        assert_eq!(named("none"), Some([0.0; 4]));
        assert_eq!(
            named("gray50"),
            Some([127.0 / 255.0, 127.0 / 255.0, 127.0 / 255.0, 1.0])
        );
        assert_eq!(named("gray100"), Some([1.0; 4]));
        for (p, code) in [(0, 0.0), (1, 3.0), (33, 84.0), (67, 171.0), (99, 252.0)] {
            assert_eq!(named(&format!("gray{p}")).unwrap()[0], code / 255.0);
        }
        assert_eq!(named("gray101"), None);
        assert_eq!(named("nosuchcolour"), None);
    }

    #[test]
    fn hex_and_functional_forms() {
        assert_eq!(hex("336699"), Some([0.2, 0.4, 0.6, 1.0]));
        assert_eq!(hex("f80"), Some([1.0, 136.0 / 255.0, 0.0, 1.0]));
        assert_eq!(hex("33669980").map(|c| c[3]), Some(128.0 / 255.0));
        assert_eq!(hex("ffff00000000"), Some([1.0, 0.0, 0.0, 1.0]));
        assert_eq!(hex("12345"), None);
        assert_eq!(hex("zzz"), None);
        assert_eq!(functional("rgb", "10%,20%,30%"), Some([0.1, 0.2, 0.3, 1.0]));
        assert_eq!(
            functional("rgb", "26, 51, 77"),
            Some([26.0 / 255.0, 0.2, 77.0 / 255.0, 1.0])
        );
        assert_eq!(
            functional("rgba", "255,0,0,0.5"),
            Some([1.0, 0.0, 0.0, 0.5])
        );
        assert_eq!(functional("gray", "50%"), Some([0.5, 0.5, 0.5, 1.0]));
        let green = functional("hsl", "120,100%,50%").unwrap();
        assert!(
            (green[0]).abs() < 1e-12 && (green[1] - 1.0).abs() < 1e-12 && green[2].abs() < 1e-12
        );
        assert_eq!(functional("rgb", "1,2"), None);
        assert_eq!(functional("sin", "1"), None);
    }
}
