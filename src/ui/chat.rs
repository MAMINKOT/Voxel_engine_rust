// System HUD Chat (`src/ui/chat.rs`):
//   • Displays color-coded system & gameplay notifications in the bottom-left corner of the screen
//     (above the HUD hotbar).
//   • Each `ChatMessage` lives for `6.0` seconds (`CHAT_MESSAGE_LIFETIME`) and smoothly fades out
//     over its final `1.5` seconds.

use egui::{Align2, Color32, Context, FontId, Frame, Id, Margin, Rounding, Stroke, Vec2};

pub const CHAT_MESSAGE_LIFETIME: f32 = 6.0;
const CHAT_FADE_DURATION: f32 = 1.5;
const MAX_CHAT_MESSAGES: usize = 10;

#[derive(Clone, Debug)]
pub struct ChatMessage {
    pub text: String,
    pub color: egui::Color32,
    /// Remaining lifetime in seconds (initialised to `6.0` seconds).
    pub timestamp: f32,
}

#[derive(Default)]
pub struct SystemChat {
    pub messages: Vec<ChatMessage>,
}

impl SystemChat {
    pub fn new() -> Self {
        Self {
            messages: Vec::new(),
        }
    }

    pub fn push(&mut self, text: impl Into<String>, color: Color32) {
        let msg = ChatMessage {
            text: text.into(),
            color,
            timestamp: CHAT_MESSAGE_LIFETIME,
        };
        log::info!("[Chat] {}", msg.text);
        self.messages.push(msg);
        if self.messages.len() > MAX_CHAT_MESSAGES {
            let excess = self.messages.len() - MAX_CHAT_MESSAGES;
            self.messages.drain(0..excess);
        }
    }

    #[allow(dead_code)]
    pub fn info(&mut self, text: impl Into<String>) {
        self.push(text, Color32::WHITE);
    }

    pub fn success(&mut self, text: impl Into<String>) {
        self.push(text, Color32::from_rgb(85, 240, 120));
    }

    pub fn error(&mut self, text: impl Into<String>) {
        self.push(text, Color32::from_rgb(255, 95, 80));
    }

    /// Advances message timers by `dt` seconds and removes expired (`<= 0.0s`) entries.
    pub fn update(&mut self, dt: f32) {
        if self.messages.is_empty() {
            return;
        }
        for msg in &mut self.messages {
            msg.timestamp -= dt;
        }
        self.messages.retain(|m| m.timestamp > 0.0);
    }

    /// Renders active chat messages in the bottom-left corner of the HUD (above the hotbar).
    pub fn draw(&self, ctx: &Context) {
        if self.messages.is_empty() {
            return;
        }

        egui::Area::new(Id::new("hud_system_chat"))
            .anchor(Align2::LEFT_BOTTOM, Vec2::new(14.0, -76.0))
            .interactable(false)
            .show(ctx, |ui| {
                ui.vertical(|ui| {
                    ui.spacing_mut().item_spacing = Vec2::new(0.0, 4.0);
                    for msg in &self.messages {
                        let fade = (msg.timestamp / CHAT_FADE_DURATION).clamp(0.0, 1.0);
                        let alpha = (fade * 255.0).round() as u8;
                        let bg_alpha = (fade * 185.0).round() as u8;
                        let border_alpha = (fade * 95.0).round() as u8;
                        let text_col = Color32::from_rgba_unmultiplied(
                            msg.color.r(),
                            msg.color.g(),
                            msg.color.b(),
                            alpha,
                        );

                        Frame::none()
                            .fill(Color32::from_black_alpha(bg_alpha))
                            .rounding(Rounding::same(5.0))
                            .inner_margin(Margin::symmetric(10.0, 5.0))
                            .stroke(Stroke::new(
                                1.0_f32,
                                Color32::from_white_alpha(border_alpha),
                            ))
                            .show(ui, |ui| {
                                ui.label(
                                    egui::RichText::new(&msg.text)
                                        .font(FontId::proportional(13.5))
                                        .strong()
                                        .color(text_col),
                                );
                            });
                    }
                });
            });
    }
}
