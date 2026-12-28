import {themes as prismThemes} from 'prism-react-renderer';
import remarkMath from 'remark-math';
import rehypeKatex from 'rehype-katex';
import type {Config} from '@docusaurus/types';
import type * as Preset from '@docusaurus/preset-classic';

// Docs for rp, the DuckDB regular paving histogram extension. Set up after duck-emeans' site (MIT).
// .github/workflows/pages.yml publishes the build at https://oluies.github.io/duckdb-rp/, the playground under
// /demo/ and the marimo notebook under /notebook/.

const config: Config = {
  title: 'rp: regular paving histograms for DuckDB',
  tagline: 'Adaptive multivariate histograms in SQL, after Sainudiin, Tucker & Wiklund and the book ScaSCatBiT.',
  favicon: 'img/favicon.svg',

  url: 'https://oluies.github.io',
  baseUrl: '/duckdb-rp/',
  trailingSlash: true,

  organizationName: 'oluies',
  projectName: 'duckdb-rp',

  onBrokenLinks: 'throw',
  onBrokenAnchors: 'throw',

  i18n: {defaultLocale: 'en', locales: ['en']},

  presets: [
    [
      'classic',
      {
        docs: {
          sidebarPath: './sidebars.ts',
          routeBasePath: '/',
          editUrl: 'https://github.com/oluies/duckdb-rp/tree/main/website/',
          // $...$ and $$...$$ typeset by KaTeX; its stylesheet is bundled, not loaded from a CDN.
          remarkPlugins: [remarkMath],
          rehypePlugins: [rehypeKatex],
        },
        blog: false,
        theme: {customCss: ['./src/css/custom.css', './node_modules/katex/dist/katex.min.css']},
      } satisfies Preset.Options,
    ],
  ],

  markdown: {hooks: {onBrokenMarkdownLinks: 'throw'}},

  themeConfig: {
    image: 'img/social-card.png', // og:image and twitter:image; made by make social_preview
    navbar: {
      title: 'rp',
      logo: {alt: 'rp', src: 'img/favicon.svg', href: '/'},
      items: [
        {type: 'docSidebar', sidebarId: 'docsSidebar', position: 'left', label: 'Docs'},
        {href: 'https://oluies.github.io/duckdb-rp/demo/playground.html', label: 'Playground', position: 'left'},
        {href: 'https://oluies.github.io/duckdb-rp/notebook/', label: 'Notebook', position: 'left'},
        {href: 'https://github.com/oluies/duckdb-rp', label: 'GitHub', position: 'right'},
      ],
    },
    colorMode: {defaultMode: 'light', disableSwitch: true, respectPrefersColorScheme: false},
    footer: {
      style: 'dark',
      links: [
        {
          title: 'Docs',
          items: [
            {label: 'Getting started', to: '/getting-started/'},
            {label: 'Explained', to: '/explained/'},
            {label: 'SQL functions', to: '/functions/'},
          ],
        },
        {
          title: 'Sources',
          items: [
            {label: 'Paper (arXiv:2012.14847)', href: 'https://arxiv.org/abs/2012.14847'},
            {label: 'Book (ScaSCatBiT)', href: 'https://vake.works/books/ScaSCatBiT/'},
            {label: 'SparkDensityTree', href: 'https://git.vake.works/lamastex/SparkDensityTree'},
            {label: 'ProveDog', href: 'https://git.vake.works/lamastex/provedog'},
            {label: 'SparksInTheDark', href: 'https://github.com/gallenaxel/SparksInTheDark'},
            {label: 'distributed-histogram-trees', href: 'https://gitlab.com/tilowiklund/distributed-histogram-trees'},
          ],
        },
      ],
      copyright: `Apache-2.0. Copyright © ${new Date().getFullYear()} Örjan Lundberg.`,
    },
    prism: {theme: prismThemes.github, darkTheme: prismThemes.dracula, additionalLanguages: ['sql', 'bash']},
  } satisfies Preset.ThemeConfig,
};

export default config;
