const path = require('node:path');
const express = require('express');
const session = require('express-session');
const dotenv = require('dotenv');
const cors = require('cors');
const multer = require('multer');
const helmet = require('helmet');
const passport = require('passport');
const GoogleStrategy = require('passport-google-oauth20').Strategy;
const { FormData, Blob } = require('undici');
const { v4: uuid } = require('uuid');

dotenv.config({ path: path.resolve(__dirname, '../.env') });

const app = express();
const isProduction = process.env.NODE_ENV === 'production';

const requiredEnvVars = [
  'SESSION_SECRET',
  'ASSEMBLYAI_API_KEY',
  'SAVE_WEBHOOK_URL',
  'WHATSAPP_WEBHOOK_URL',
  'CLEANTEXT_WEBHOOK_URL',
  'PROCESS_WEBHOOK_URL',
  'GOOGLE_CLIENT_ID',
  'GOOGLE_CLIENT_SECRET',
  'GOOGLE_CALLBACK_URL',
  'POST_AUTH_REDIRECT_URL',
  'LOGIN_PAGE_URL',
];

const missingEnv = requiredEnvVars.filter((key) => !process.env[key]);
if (missingEnv.length) {
  throw new Error(`Missing required environment variables: ${missingEnv.join(', ')}`);
}

const config = {
  port: Number(process.env.PORT || 4000),
  sessionSecret: process.env.SESSION_SECRET,
  allowedEmailDomain: (process.env.ALLOWED_EMAIL_DOMAIN || 'draas.com').toLowerCase(),
  devAllowedEmails: parseEmailList(process.env.DEV_ALLOWED_EMAILS),
  assemblyApiKey: process.env.ASSEMBLYAI_API_KEY,
  saveWebhookUrl: process.env.SAVE_WEBHOOK_URL,
  whatsappWebhookUrl: process.env.WHATSAPP_WEBHOOK_URL,
  cleanTextWebhookUrl: process.env.CLEANTEXT_WEBHOOK_URL,
  promptEnhancerWebhookUrl: process.env.PROCESS_WEBHOOK_URL,
  corsOrigins: parseOrigins(process.env.CORS_ORIGINS),
  loginPageUrl: process.env.LOGIN_PAGE_URL,
  postAuthRedirectUrl: process.env.POST_AUTH_REDIRECT_URL,
  googleClientId: process.env.GOOGLE_CLIENT_ID,
  googleClientSecret: process.env.GOOGLE_CLIENT_SECRET,
  googleCallbackUrl: process.env.GOOGLE_CALLBACK_URL,
  maxUploadBytes: Number(process.env.MAX_UPLOAD_BYTES || 25 * 1024 * 1024),
  transcriptionPollIntervalMs: Number(process.env.TRANSCRIPTION_POLL_INTERVAL_MS || 2000),
  transcriptionMaxAttempts: Number(process.env.TRANSCRIPTION_MAX_ATTEMPTS || 90),
};

const corsAllowedOrigins = new Set(config.corsOrigins);
const allowedRedirectOrigins = buildAllowedRedirectOrigins();
const devAllowedEmailSet = new Set(config.devAllowedEmails);

function parseOrigins(value) {
  if (!value) return [];
  return value
    .split(',')
    .map((origin) => origin.trim())
    .filter(Boolean);
}

function parseEmailList(value) {
  if (!value) return [];
  return value
    .split(',')
    .map((email) => email.trim().toLowerCase())
    .filter(Boolean);
}

if (isProduction) {
  app.set('trust proxy', 1);
}

app.use(helmet());
app.use(
  cors({
    origin(origin, callback) {
      if (!origin) {
        return callback(null, true); // Allow non-browser tools
      }
      if (!config.corsOrigins.length || corsAllowedOrigins.has(origin)) {
        return callback(null, true);
      }
      return callback(new Error('Not allowed by CORS'));
    },
    credentials: true,
  }),
);
app.use(express.json({ limit: '5mb' }));
app.use(express.urlencoded({ extended: true }));

const sessionName = 'transcribe.sid';
const sessionSameSite = isProduction ? 'none' : 'lax';

app.use(
  session({
    name: sessionName,
    secret: config.sessionSecret,
    resave: false,
    saveUninitialized: false,
    cookie: {
      httpOnly: true,
      secure: isProduction,
      sameSite: sessionSameSite,
      maxAge: 1000 * 60 * 60 * 8, // 8 hours
    },
  }),
);

app.use(passport.initialize());
app.use(passport.session());

const upload = multer({
  storage: multer.memoryStorage(),
  limits: {
    fileSize: config.maxUploadBytes,
  },
});

app.get('/healthz', (req, res) => {
  res.json({
    status: 'ok',
    timestamp: new Date().toISOString(),
  });
});

app.get('/auth/me', (req, res) => {
  if (!req.session.user) {
    return res.status(401).json({ error: 'Unauthorized' });
  }
  return res.json(req.session.user);
});

app.get('/auth/google', (req, res, next) => {
  const redirectUrl = sanitizeRedirectUrl(req.query.next);
  req.session.authRedirect = redirectUrl;
  passport.authenticate('google', {
    scope: ['profile', 'email'],
    prompt: 'select_account',
    hd: config.allowedEmailDomain,
  })(req, res, next);
});

app.get('/auth/google/callback', (req, res, next) => {
  passport.authenticate('google', (err, user, info) => {
    if (err) {
      return next(err);
    }
    if (!user) {
      const failureReason = info?.reason || 'oauth_failed';
      return res.redirect(buildFailureRedirect(failureReason));
    }
    return req.login(user, (loginError) => {
      if (loginError) {
        return next(loginError);
      }
      req.session.user = user;
      const redirectTarget = req.session.authRedirect || config.postAuthRedirectUrl;
      delete req.session.authRedirect;
      return res.redirect(redirectTarget);
    });
  })(req, res, next);
});

app.post('/auth/logout', (req, res, next) => {
  if (!req.session) {
    return res.json({ success: true });
  }
  return req.session.destroy((destroyError) => {
    if (destroyError) {
      return next(destroyError);
    }
    res.clearCookie(sessionName, {
      path: '/',
      sameSite: sessionSameSite,
      secure: isProduction,
    });
    return res.json({ success: true });
  });
});

app.post('/api/transcriptions', requireAuth, upload.single('audioFile'), async (req, res, next) => {
  try {
    if (!req.file) {
      return res.status(400).json({ error: 'Audio file is required.' });
    }
    const model = req.body?.model === 'nano' ? 'nano' : 'standard';
    const uploadUrl = await uploadAudioToAssembly(req.file.buffer);
    const transcriptId = await requestTranscript(uploadUrl, model);
    const transcriptResult = await pollTranscription(transcriptId);

    return res.json({
      transcriptId,
      status: transcriptResult.status,
      text: transcriptResult.text || '',
    });
  } catch (error) {
    return next(error);
  }
});

app.post('/api/save', requireAuth, upload.single('audioFile'), async (req, res, next) => {
  try {
    const { transcription } = req.body || {};
    if (!transcription) {
      return res.status(400).json({ error: 'Transcription text is required.' });
    }

    const formData = new FormData();
    formData.append('transcription', transcription);

    if (req.file) {
      const fileName = req.file.originalname || `recording-${uuid()}.webm`;
      const blob = new Blob([req.file.buffer], { type: req.file.mimetype || 'audio/webm' });
      formData.append('audioFile', blob, fileName);
    }

    const response = await fetch(config.saveWebhookUrl, {
      method: 'POST',
      body: formData,
    });

    const payload = await parseWebhookResponse(response);
    if (!response.ok) {
      throw new Error(`Save webhook error (${response.status}): ${stringifyPayload(payload)}`);
    }

    return res.json({
      success: true,
      remote: payload,
    });
  } catch (error) {
    return next(error);
  }
});

app.post('/api/format', requireAuth, async (req, res, next) => {
  try {
    const { format, transcription } = req.body || {};
    if (!format || !transcription) {
      return res.status(400).json({ error: 'format and transcription are required.' });
    }

    const webhookUrl = mapFormatToWebhook(format);
    if (!webhookUrl) {
      return res.status(400).json({ error: 'Unsupported format requested.' });
    }

    const response = await fetch(webhookUrl, {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify({ transcription }),
    });

    const payload = await parseWebhookResponse(response);
    if (!response.ok) {
      throw new Error(`Formatting webhook error (${response.status}): ${stringifyPayload(payload)}`);
    }

    const formattedText = extractFormattedText(payload);
    const formattedKind = detectFormattedKind(formattedText, format);

    return res.json({
      format,
      formattedText,
      formattedKind,
      raw: payload,
    });
  } catch (error) {
    return next(error);
  }
});

app.use((err, req, res, next) => {
  if (err.message === 'Not allowed by CORS') {
    return res.status(403).json({ error: 'Origin not allowed' });
  }
  if (err instanceof multer.MulterError) {
    return res.status(400).json({ error: err.message });
  }
  // eslint-disable-next-line no-console
  console.error('[Server Error]', err);
  return res.status(500).json({ error: err.message || 'Internal server error' });
});

const server = app.listen(config.port, () => {
  // eslint-disable-next-line no-console
  console.log(`Secure transcription backend listening on port ${config.port}`);
});

process.on('SIGTERM', () => {
  server.close(() => {
    process.exit(0);
  });
});

function requireAuth(req, res, next) {
  if (!req.session?.user) {
    return res.status(401).json({ error: 'Unauthorized' });
  }
  return next();
}

async function uploadAudioToAssembly(buffer) {
  const response = await fetch('https://api.assemblyai.com/v2/upload', {
    method: 'POST',
    headers: {
      Authorization: config.assemblyApiKey,
    },
    body: buffer,
  });
  if (!response.ok) {
    const errorText = await response.text();
    throw new Error(`AssemblyAI upload failed (${response.status}): ${errorText}`);
  }
  const data = await response.json();
  if (!data.upload_url) {
    throw new Error('AssemblyAI upload response missing upload_url');
  }
  return data.upload_url;
}

async function requestTranscript(audioUrl, model) {
  const body = { audio_url: audioUrl };
  if (model === 'nano') {
    body.speech_model = 'nano';
  }
  const response = await fetch('https://api.assemblyai.com/v2/transcript', {
    method: 'POST',
    headers: {
      Authorization: config.assemblyApiKey,
      'Content-Type': 'application/json',
    },
    body: JSON.stringify(body),
  });
  if (!response.ok) {
    const errorText = await response.text();
    throw new Error(`AssemblyAI transcript request failed (${response.status}): ${errorText}`);
  }
  const data = await response.json();
  if (!data.id) {
    throw new Error('AssemblyAI transcript response missing id');
  }
  return data.id;
}

async function pollTranscription(transcriptId) {
  for (let attempt = 0; attempt < config.transcriptionMaxAttempts; attempt += 1) {
    await delay(config.transcriptionPollIntervalMs);
    const response = await fetch(`https://api.assemblyai.com/v2/transcript/${transcriptId}`, {
      method: 'GET',
      headers: {
        Authorization: config.assemblyApiKey,
      },
    });
    if (!response.ok) {
      const errorText = await response.text();
      throw new Error(`AssemblyAI status check failed (${response.status}): ${errorText}`);
    }
    const data = await response.json();
    if (data.status === 'completed') {
      return data;
    }
    if (data.status === 'error') {
      throw new Error(`AssemblyAI transcription failed: ${data.error || 'Unknown error'}`);
    }
  }
  throw new Error('AssemblyAI transcription timed out');
}

function mapFormatToWebhook(format) {
  if (format === 'whatsapp') return config.whatsappWebhookUrl;
  if (format === 'email') return config.cleanTextWebhookUrl;
  if (format === 'promptEnhancer') return config.promptEnhancerWebhookUrl;
  return null;
}

async function parseWebhookResponse(response) {
  const contentType = response.headers.get('content-type') || '';
  if (contentType.includes('application/json')) {
    return response.json();
  }
  const text = await response.text();
  try {
    return JSON.parse(text);
  } catch (error) {
    return text;
  }
}

function extractFormattedText(payload) {
  if (!payload) return '';
  if (typeof payload === 'string') return payload;
  if (payload.formattedText) return payload.formattedText;
  if (payload.response?.text) return payload.response.text;
  if (payload.response?.html) return payload.response.html;
  if (payload.text) return payload.text;
  if (payload.html) return payload.html;
  if (payload.result) return payload.result;
  return '';
}

function detectFormattedKind(text, format) {
  if (!text) return 'text';
  if (format === 'whatsapp') return 'text';
  return /<\s*[a-z][^>]*>/i.test(text) ? 'html' : 'text';
}

function stringifyPayload(payload) {
  if (typeof payload === 'string') {
    return payload;
  }
  try {
    return JSON.stringify(payload);
  } catch (error) {
    return '[unserializable payload]';
  }
}

function delay(ms) {
  return new Promise((resolve) => setTimeout(resolve, ms));
}

function buildAllowedRedirectOrigins() {
  const origins = new Set();
  [config.postAuthRedirectUrl, config.loginPageUrl, ...config.corsOrigins].forEach((value) => {
    if (!value) return;
    try {
      const parsed = new URL(value, 'http://localhost');
      origins.add(parsed.origin);
    } catch (error) {
      // ignore malformed values
    }
  });
  return origins;
}

function sanitizeRedirectUrl(candidate, fallback = config.postAuthRedirectUrl) {
  if (!candidate) return fallback;
  try {
    const resolved = new URL(candidate, fallback);
    if (allowedRedirectOrigins.has(resolved.origin)) {
      return resolved.toString();
    }
    return fallback;
  } catch (error) {
    return fallback;
  }
}

function buildFailureRedirect(reason = 'oauth_failed') {
  try {
    const url = new URL(config.loginPageUrl);
    url.searchParams.set('reason', reason);
    url.searchParams.set('ts', Date.now().toString());
    return url.toString();
  } catch (error) {
    return config.loginPageUrl;
  }
}

passport.serializeUser((user, done) => {
  done(null, user);
});

passport.deserializeUser((obj, done) => {
  done(null, obj);
});

passport.use(
  new GoogleStrategy(
    {
      clientID: config.googleClientId,
      clientSecret: config.googleClientSecret,
      callbackURL: config.googleCallbackUrl,
    },
    (accessToken, refreshToken, profile, done) => {
      try {
        const email = (profile.emails && profile.emails[0] && profile.emails[0].value
          ? profile.emails[0].value
          : '').toLowerCase();
        if (!email) {
          return done(null, false, { reason: 'missing-email' });
        }
        const matchesDomain = email.endsWith(`@${config.allowedEmailDomain}`);
        const matchesDevOverride = devAllowedEmailSet.has(email);
        if (!matchesDomain && !matchesDevOverride) {
          return done(null, false, { reason: 'invalid-domain' });
        }
        const user = {
          email,
          name: profile.displayName || profile.name?.givenName || 'Unknown User',
          picture: profile.photos && profile.photos[0] ? profile.photos[0].value : null,
          provider: 'google',
          lastLoginAt: new Date().toISOString(),
          allowedByOverride: matchesDevOverride,
        };
        return done(null, user);
      } catch (error) {
        return done(error);
      }
    },
  ),
);

