/// Static choices shown in the UI.
class StyleOption {
  const StyleOption(this.id, this.label, this.suffix);
  final String id;
  final String label;
  final String suffix; // appended to the prompt; the user's own words are kept as typed
}

const styles = <StyleOption>[
  StyleOption('none', 'None', ''),
  StyleOption('photo', 'Photo', 'professional photograph, natural light, sharp focus, detailed'),
  StyleOption('cinematic', 'Cinematic', 'cinematic film still, dramatic lighting, shallow depth of field, film grain'),
  StyleOption('portrait', 'Portrait', 'professional portrait photography, 85mm lens, soft studio light, detailed skin'),
  StyleOption('product', 'Product', 'studio product photography, clean background, softbox lighting, crisp reflections'),
  StyleOption('fashion', 'Fashion', 'editorial fashion photography, magazine quality, studio lighting'),
  StyleOption('architecture', 'Architecture', 'architectural visualization, wide angle, balanced composition'),
  StyleOption('landscape', 'Landscape', 'landscape photography, golden hour, wide vista, high detail'),
  StyleOption('anime', 'Anime', 'anime illustration, clean line art, cel shading, vibrant'),
  StyleOption('illustration', 'Illustration', 'digital illustration, detailed, rich colors'),
  StyleOption('concept', 'Concept art', 'concept art, matte painting, epic scale, atmospheric'),
  StyleOption('character', 'Character', 'character design sheet, full body, clean background'),
  StyleOption('poster', 'Poster', 'poster design, bold composition, graphic layout'),
  StyleOption('logo', 'Logo', 'minimal vector logo, flat design, simple shapes, white background'),
  StyleOption('wallpaper', 'Wallpaper', 'high detail wallpaper, striking composition'),
  StyleOption('social', 'Social', 'eye-catching social media graphic, bold colors, clean layout'),
];

class AspectOption {
  const AspectOption(this.label, this.ratio, this.w, this.h);
  final String label;
  final String ratio;
  final int w;
  final int h;
  double get value => w / h;
}

const aspects = <AspectOption>[
  AspectOption('Square', '1:1', 1, 1),
  AspectOption('Landscape', '16:9', 16, 9),
  AspectOption('Wallpaper', '9:16', 9, 16),
  AspectOption('Photo', '4:3', 4, 3),
  AspectOption('Portrait', '3:4', 3, 4),
  AspectOption('Classic', '3:2', 3, 2),
  AspectOption('Tall', '2:3', 2, 3),
  AspectOption('Cinema', '21:9', 21, 9),
];

class ModeOption {
  const ModeOption(this.id, this.label, this.detail);
  final String id;
  final String label;
  final String detail;
}

const modes = <ModeOption>[
  ModeOption('fast', 'Fast', 'One model, fewer steps, no correction'),
  ModeOption('balanced', 'Balanced', 'Standard steps, quality check, 1 correction pass'),
  ModeOption('quality', 'Quality', '3 candidates from up to 2 models, up to 3 correction passes'),
  ModeOption('ultra', 'Ultra', 'Quality + SD 1.5 tiled high-resolution refinement'),
];

/// Output long-side choices. null = model's native resolution.
const resolutions = <(String, int?)>[
  ('Native', null),
  ('512', 512),
  ('768', 768),
  ('1024', 1024),
  ('2K', 2048),
  ('4K', 4096),
];

const modelNames = <String, String>{
  'auto': 'Auto',
  'sd15': 'Stable Diffusion 1.5',
  'sd15_mobile': 'SD 1.5 LCM (on this phone)',
  'sana': 'Sana 0.6B',
  'pixart': 'PixArt-Alpha',
  'wurstchen': 'Würstchen v2',
  'opencv': 'Exact adjustment',
  'upload': 'Imported',
};

String modelName(String key) => modelNames[key] ?? key;

const examplePrompts = <String>[
  'A cinematic mountain landscape at dawn, mist in the valleys',
  'Professional portrait of an elderly fisherman, weathered skin, soft window light',
  'A glass perfume bottle on black marble, studio product shot',
  'Two red apples to the left of a blue ceramic vase on a wooden table',
  'A futuristic city street at night, neon reflections on wet asphalt',
  'Anime girl reading under a cherry blossom tree, spring afternoon',
  'Modern minimalist living room, floor-to-ceiling windows, morning light',
  'Concept art of a floating island with waterfalls, epic scale',
];

const editExamples = <String>[
  'Change the background to a beach',
  'Make the shirt black',
  'Add a mountain behind the subject',
  'Remove the selected object',
  'Make the image cinematic',
  'Change the lighting to sunset',
  'Convert the image into an illustration',
  'Improve the selected facial region',
  'Extend the image horizontally',
];

const sd15Schedulers = <(String, String)>[
  ('default', 'Default'),
  ('dpmpp_2m_karras', 'DPM++ 2M Karras'),
  ('euler', 'Euler'),
  ('euler_a', 'Euler Ancestral'),
  ('ddim', 'DDIM'),
  ('unipc', 'UniPC'),
];
